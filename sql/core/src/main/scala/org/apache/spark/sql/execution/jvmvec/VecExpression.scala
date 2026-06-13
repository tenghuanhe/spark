/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.apache.spark.sql.execution.jvmvec

import org.apache.spark.sql.execution.vectorized.{OnHeapColumnVector, WritableColumnVector}
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector}

// --- Ownership-tracking result ---

/**
 * Result of evaluating a [[VecExpression]] over a [[ColumnarBatch]].
 *
 * - [[BorrowedCol]]: the column is owned by the input batch; caller must NOT close it.
 * - [[OwnedCol]]: a freshly allocated column; caller MUST close it when done.
 */
sealed trait ColResult extends AutoCloseable {
  def column: ColumnVector
}

/** Wraps an input-batch column; close() is a no-op. */
final class BorrowedCol(val column: ColumnVector) extends ColResult {
  override def close(): Unit = () // intentional no-op
}

/** Wraps a freshly-allocated OnHeapColumnVector that this result owns. */
final class OwnedCol(val vec: OnHeapColumnVector) extends ColResult {
  override def column: ColumnVector = vec
  override def close(): Unit = vec.close()
}

object ColResult {
  def borrow(col: ColumnVector): ColResult = new BorrowedCol(col)
  def own(vec: OnHeapColumnVector): ColResult = new OwnedCol(vec)
}

// --- Core trait ---

/**
 * A whole-column expression evaluated over a [[ColumnarBatch]].
 *
 * Contract:
 *   - `eval` returns a [[ColResult]]; caller is responsible for calling `.close()` on it.
 *   - Intermediate child results are closed inside `eval` before returning.
 *   - Expressions are serializable (case classes / simple fields only).
 */
trait VecExpression extends Serializable {
  def dataType: DataType
  def nullable: Boolean

  /** Evaluate over `numRows` rows from `batch`. Caller must close the returned ColResult. */
  def eval(batch: ColumnarBatch, numRows: Int): ColResult
}

// --- Internal helpers ---

private[jvmvec] object VecUtils {

  /** True when the column has no null entries. Fast path for WritableColumnVector. */
  @inline def hasNoNulls(col: ColumnVector, numRows: Int): Boolean = col match {
    case w: WritableColumnVector => w.numNulls() == 0
    case _ =>
      var i = 0
      while (i < numRows) { if (col.isNullAt(i)) return false; i += 1 }
      true
  }

  /**
   * Set null bits of `out` to the union of null bits from `left` and `right`.
   * Both columns must have `numRows` rows.
   */
  def mergeNulls(
      out: OnHeapColumnVector,
      left: ColumnVector,
      right: ColumnVector,
      numRows: Int): Unit = {
    var i = 0
    while (i < numRows) {
      if (left.isNullAt(i) || right.isNullAt(i)) { out.putNull(i) }
      else { out.putNotNull(i) }
      i += 1
    }
  }

  /** Copy null bits from `src` to `out`. */
  def copyNulls(out: OnHeapColumnVector, src: ColumnVector, numRows: Int): Unit = {
    var i = 0
    while (i < numRows) {
      if (src.isNullAt(i)) { out.putNull(i) } else { out.putNotNull(i) }
      i += 1
    }
  }

  /**
   * Copy primitive data (not nulls) from an abstract [[ColumnVector]] into a new
   * [[OnHeapColumnVector]].  Nulls are intentionally *not* copied here; callers
   * should call `copyNulls` or `putNotNulls` separately.
   */
  def copyData(src: ColumnVector, dst: OnHeapColumnVector, numRows: Int, dt: DataType): Unit = {
    dt match {
      case BooleanType =>
        var i = 0; while (i < numRows) { dst.putBoolean(i, src.getBoolean(i)); i += 1 }
      case ByteType =>
        var i = 0; while (i < numRows) { dst.putByte(i, src.getByte(i)); i += 1 }
      case ShortType =>
        var i = 0; while (i < numRows) { dst.putShort(i, src.getShort(i)); i += 1 }
      case IntegerType | DateType =>
        var i = 0; while (i < numRows) { dst.putInt(i, src.getInt(i)); i += 1 }
      case LongType | TimestampType =>
        var i = 0; while (i < numRows) { dst.putLong(i, src.getLong(i)); i += 1 }
      case FloatType =>
        var i = 0; while (i < numRows) { dst.putFloat(i, src.getFloat(i)); i += 1 }
      case DoubleType =>
        var i = 0; while (i < numRows) { dst.putDouble(i, src.getDouble(i)); i += 1 }
      case StringType =>
        var i = 0; while (i < numRows) {
          if (!src.isNullAt(i)) { dst.putByteArray(i, src.getUTF8String(i).getBytes) }
          i += 1
        }
      case BinaryType =>
        var i = 0; while (i < numRows) {
          if (!src.isNullAt(i)) { dst.putByteArray(i, src.getBinary(i)) }
          i += 1
        }
      case d: DecimalType =>
        var i = 0; while (i < numRows) {
          if (!src.isNullAt(i)) {
            dst.putDecimal(i, src.getDecimal(i, d.precision, d.scale), d.precision)
          }
          i += 1
        }
      case other => throw new UnsupportedOperationException(s"copyData: unsupported type $other")
    }
  }
}

// --- Leaf expressions ---

/**
 * Returns the column at `ordinal` from the input batch without copying (zero allocation).
 * Result is a [[BorrowedCol]] - caller must NOT close it independently of the input batch.
 */
final case class VecBoundReference(ordinal: Int, dataType: DataType, nullable: Boolean)
    extends VecExpression {
  override def eval(batch: ColumnarBatch, numRows: Int): ColResult =
    ColResult.borrow(batch.column(ordinal))
}

/**
 * Scalar constant expanded to `numRows` copies.  If `value` is null the whole column is null.
 */
final case class VecLiteral(value: Any, dataType: DataType) extends VecExpression {
  override def nullable: Boolean = value == null

  override def eval(batch: ColumnarBatch, numRows: Int): ColResult = {
    val out = new OnHeapColumnVector(numRows, dataType)
    if (value == null) {
      out.putNulls(0, numRows)
    } else {
      out.putNotNulls(0, numRows)
      dataType match {
        case BooleanType =>
          out.putBooleans(0, numRows, value.asInstanceOf[Boolean])
        case ByteType =>
          out.putBytes(0, numRows, value.asInstanceOf[Byte])
        case ShortType =>
          out.putShorts(0, numRows, value.asInstanceOf[Short])
        case IntegerType | DateType =>
          out.putInts(0, numRows, value.asInstanceOf[Int])
        case LongType | TimestampType =>
          out.putLongs(0, numRows, value.asInstanceOf[Long])
        case FloatType =>
          out.putFloats(0, numRows, value.asInstanceOf[Float])
        case DoubleType =>
          out.putDoubles(0, numRows, value.asInstanceOf[Double])
        case other =>
          throw new UnsupportedOperationException(s"VecLiteral: unsupported type $other")
      }
    }
    ColResult.own(out)
  }
}

// --- Unary alias / passthrough ---

/**
 * Transparent wrapper that carries an expression name.  Delegates directly to its child.
 */
final case class VecAlias(child: VecExpression, name: String) extends VecExpression {
  override def dataType: DataType = child.dataType
  override def nullable: Boolean = child.nullable
  override def eval(batch: ColumnarBatch, numRows: Int): ColResult = child.eval(batch, numRows)
}

// --- Unary arithmetic ---

/** Negation (unary minus).  Uses Java's wrapping semantics (no overflow check). */
final case class VecNegate(child: VecExpression, dataType: DataType) extends VecExpression {
  override def nullable: Boolean = child.nullable

  override def eval(batch: ColumnarBatch, numRows: Int): ColResult = {
    val childRes = child.eval(batch, numRows)
    try {
      val src = childRes.column
      val out = new OnHeapColumnVector(numRows, dataType)
      val hasNulls = !VecUtils.hasNoNulls(src, numRows)
      if (hasNulls) { VecUtils.copyNulls(out, src, numRows) } else { out.putNotNulls(0, numRows) }
      dataType match {
        case IntegerType =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putInt(i, -src.getInt(i)); i += 1
          }
        case LongType =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putLong(i, -src.getLong(i)); i += 1
          }
        case FloatType =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putFloat(i, -src.getFloat(i)); i += 1
          }
        case DoubleType =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putDouble(i, -src.getDouble(i)); i += 1
          }
        case other =>
          throw new UnsupportedOperationException(s"VecNegate: unsupported type $other")
      }
      ColResult.own(out)
    } finally {
      childRes.close()
    }
  }
}

// --- Binary arithmetic ---

/**
 * Base class for binary numeric arithmetic (+, -, *).
 *
 * Null propagation: output[i] is null iff left[i] or right[i] is null.
 * Overflow: uses JVM default (wrapping for int/long, IEEE 754 for float/double).
 *           ANSI/TRY modes must be rejected by [[VecColumnarRule.canVectorize]].
 */
private[jvmvec] abstract class VecBinaryArithmetic extends VecExpression {

  val left: VecExpression
  val right: VecExpression

  override def nullable: Boolean = left.nullable || right.nullable

  /**
   * Fill `out` with the arithmetic result.
   * `out`'s null bitmap has already been set; implementations should skip null rows.
   */
  protected def fill(
      out: OnHeapColumnVector,
      lCol: ColumnVector,
      rCol: ColumnVector,
      numRows: Int,
      hasNulls: Boolean): Unit

  override final def eval(batch: ColumnarBatch, numRows: Int): ColResult = {
    val lRes = left.eval(batch, numRows)
    // Protect lRes if right.eval throws
    val rRes = try {
      right.eval(batch, numRows)
    } catch {
      case e: Exception => lRes.close(); throw e
    }
    try {
      val lCol = lRes.column
      val rCol = rRes.column
      val out = new OnHeapColumnVector(numRows, dataType)
      val hasNulls = !VecUtils.hasNoNulls(lCol, numRows) || !VecUtils.hasNoNulls(rCol, numRows)
      if (hasNulls) {
        VecUtils.mergeNulls(out, lCol, rCol, numRows)
      } else {
        out.putNotNulls(0, numRows)
      }
      fill(out, lCol, rCol, numRows, hasNulls)
      ColResult.own(out)
    } finally {
      lRes.close()
      rRes.close()
    }
  }
}

/** Columnar addition. */
final case class VecAdd(left: VecExpression, right: VecExpression, dataType: DataType)
    extends VecBinaryArithmetic {
  override protected def fill(
      out: OnHeapColumnVector, l: ColumnVector, r: ColumnVector,
      n: Int, hasNulls: Boolean): Unit =
    dataType match {
      case IntegerType =>
        var i = 0; while (i < n) {
          if (!hasNulls || !out.isNullAt(i)) out.putInt(i, l.getInt(i) + r.getInt(i)); i += 1
        }
      case LongType =>
        var i = 0; while (i < n) {
          if (!hasNulls || !out.isNullAt(i)) out.putLong(i, l.getLong(i) + r.getLong(i)); i += 1
        }
      case FloatType =>
        var i = 0; while (i < n) {
          if (!hasNulls || !out.isNullAt(i)) {
            out.putFloat(i, l.getFloat(i) + r.getFloat(i))
          }
          i += 1
        }
      case DoubleType =>
        var i = 0; while (i < n) {
          if (!hasNulls || !out.isNullAt(i)) { out.putDouble(i, l.getDouble(i) + r.getDouble(i)) }
          i += 1
        }
      case other => throw new UnsupportedOperationException(s"VecAdd: unsupported type $other")
    }
}

/** Columnar subtraction. */
final case class VecSubtract(left: VecExpression, right: VecExpression, dataType: DataType)
    extends VecBinaryArithmetic {
  override protected def fill(
      out: OnHeapColumnVector, l: ColumnVector, r: ColumnVector,
      n: Int, hasNulls: Boolean): Unit =
    dataType match {
      case IntegerType =>
        var i = 0; while (i < n) {
          if (!hasNulls || !out.isNullAt(i)) out.putInt(i, l.getInt(i) - r.getInt(i)); i += 1
        }
      case LongType =>
        var i = 0; while (i < n) {
          if (!hasNulls || !out.isNullAt(i)) out.putLong(i, l.getLong(i) - r.getLong(i)); i += 1
        }
      case FloatType =>
        var i = 0; while (i < n) {
          if (!hasNulls || !out.isNullAt(i)) {
            out.putFloat(i, l.getFloat(i) - r.getFloat(i))
          }
          i += 1
        }
      case DoubleType =>
        var i = 0; while (i < n) {
          if (!hasNulls || !out.isNullAt(i)) { out.putDouble(i, l.getDouble(i) - r.getDouble(i)) }
          i += 1
        }
      case other =>
        throw new UnsupportedOperationException(s"VecSubtract: unsupported type $other")
    }
}

/** Columnar multiplication. */
final case class VecMultiply(left: VecExpression, right: VecExpression, dataType: DataType)
    extends VecBinaryArithmetic {
  override protected def fill(
      out: OnHeapColumnVector, l: ColumnVector, r: ColumnVector,
      n: Int, hasNulls: Boolean): Unit =
    dataType match {
      case IntegerType =>
        var i = 0; while (i < n) {
          if (!hasNulls || !out.isNullAt(i)) out.putInt(i, l.getInt(i) * r.getInt(i)); i += 1
        }
      case LongType =>
        var i = 0; while (i < n) {
          if (!hasNulls || !out.isNullAt(i)) out.putLong(i, l.getLong(i) * r.getLong(i)); i += 1
        }
      case FloatType =>
        var i = 0; while (i < n) {
          if (!hasNulls || !out.isNullAt(i)) {
            out.putFloat(i, l.getFloat(i) * r.getFloat(i))
          }
          i += 1
        }
      case DoubleType =>
        var i = 0; while (i < n) {
          if (!hasNulls || !out.isNullAt(i)) { out.putDouble(i, l.getDouble(i) * r.getDouble(i)) }
          i += 1
        }
      case other =>
        throw new UnsupportedOperationException(s"VecMultiply: unsupported type $other")
    }
}

/**
 * Columnar division.  Spark's Divide always returns DoubleType.
 * IEEE 754 semantics: x/0.0 = +/-Infinity, 0.0/0.0 = NaN (no explicit zero-check).
 */
final case class VecDivide(left: VecExpression, right: VecExpression, dataType: DataType)
    extends VecBinaryArithmetic {
  override protected def fill(
      out: OnHeapColumnVector, l: ColumnVector, r: ColumnVector,
      n: Int, hasNulls: Boolean): Unit = {
    var i = 0
    while (i < n) {
      if (!hasNulls || !out.isNullAt(i)) { out.putDouble(i, l.getDouble(i) / r.getDouble(i)) }
      i += 1
    }
  }
}

// --- Null-testing expressions ---

/** IS NULL - returns a non-nullable boolean column. */
final case class VecIsNull(child: VecExpression) extends VecExpression {
  override def dataType: DataType = BooleanType
  override def nullable: Boolean = false

  override def eval(batch: ColumnarBatch, numRows: Int): ColResult = {
    val childRes = child.eval(batch, numRows)
    try {
      val src = childRes.column
      val out = new OnHeapColumnVector(numRows, BooleanType)
      out.putNotNulls(0, numRows)
      var i = 0; while (i < numRows) { out.putBoolean(i, src.isNullAt(i)); i += 1 }
      ColResult.own(out)
    } finally {
      childRes.close()
    }
  }
}

/** IS NOT NULL - returns a non-nullable boolean column. */
final case class VecIsNotNull(child: VecExpression) extends VecExpression {
  override def dataType: DataType = BooleanType
  override def nullable: Boolean = false

  override def eval(batch: ColumnarBatch, numRows: Int): ColResult = {
    val childRes = child.eval(batch, numRows)
    try {
      val src = childRes.column
      val out = new OnHeapColumnVector(numRows, BooleanType)
      out.putNotNulls(0, numRows)
      var i = 0; while (i < numRows) { out.putBoolean(i, !src.isNullAt(i)); i += 1 }
      ColResult.own(out)
    } finally {
      childRes.close()
    }
  }
}

// --- Boolean logic ---

/**
 * SQL three-valued AND.
 *   false AND anything = false (not null)
 *   true  AND true      = true
 *   true  AND null      = null
 *   null  AND false     = false
 *   null  AND null      = null
 */
final case class VecAnd(left: VecExpression, right: VecExpression) extends VecExpression {
  override def dataType: DataType = BooleanType
  override def nullable: Boolean = left.nullable || right.nullable

  override def eval(batch: ColumnarBatch, numRows: Int): ColResult = {
    val lRes = left.eval(batch, numRows)
    val rRes = try {
      right.eval(batch, numRows)
    } catch {
      case e: Exception => lRes.close(); throw e
    }
    try {
      val lCol = lRes.column
      val rCol = rRes.column
      val out = new OnHeapColumnVector(numRows, BooleanType)
      var i = 0
      while (i < numRows) {
        val lNull = lCol.isNullAt(i)
        val rNull = rCol.isNullAt(i)
        val lVal = !lNull && lCol.getBoolean(i)
        val rVal = !rNull && rCol.getBoolean(i)
        // Short-circuit: if either side is definitely false, result is false
        if ((!lNull && !lVal) || (!rNull && !rVal)) {
          out.putNotNull(i); out.putBoolean(i, false)
        } else if (lNull || rNull) {
          out.putNull(i)
        } else {
          out.putNotNull(i); out.putBoolean(i, true)
        }
        i += 1
      }
      ColResult.own(out)
    } finally {
      lRes.close(); rRes.close()
    }
  }
}

/**
 * SQL three-valued OR.
 *   true  OR anything = true (not null)
 *   false OR false    = false
 *   false OR null     = null
 *   null  OR true     = true
 *   null  OR null     = null
 */
final case class VecOr(left: VecExpression, right: VecExpression) extends VecExpression {
  override def dataType: DataType = BooleanType
  override def nullable: Boolean = left.nullable || right.nullable

  override def eval(batch: ColumnarBatch, numRows: Int): ColResult = {
    val lRes = left.eval(batch, numRows)
    val rRes = try {
      right.eval(batch, numRows)
    } catch {
      case e: Exception => lRes.close(); throw e
    }
    try {
      val lCol = lRes.column
      val rCol = rRes.column
      val out = new OnHeapColumnVector(numRows, BooleanType)
      var i = 0
      while (i < numRows) {
        val lNull = lCol.isNullAt(i)
        val rNull = rCol.isNullAt(i)
        val lVal = !lNull && lCol.getBoolean(i)
        val rVal = !rNull && rCol.getBoolean(i)
        if ((!lNull && lVal) || (!rNull && rVal)) {
          out.putNotNull(i); out.putBoolean(i, true)
        } else if (lNull || rNull) {
          out.putNull(i)
        } else {
          out.putNotNull(i); out.putBoolean(i, false)
        }
        i += 1
      }
      ColResult.own(out)
    } finally {
      lRes.close(); rRes.close()
    }
  }
}

/** SQL NOT.  NOT null = null. */
final case class VecNot(child: VecExpression) extends VecExpression {
  override def dataType: DataType = BooleanType
  override def nullable: Boolean = child.nullable

  override def eval(batch: ColumnarBatch, numRows: Int): ColResult = {
    val childRes = child.eval(batch, numRows)
    try {
      val src = childRes.column
      val out = new OnHeapColumnVector(numRows, BooleanType)
      val hasNulls = !VecUtils.hasNoNulls(src, numRows)
      if (hasNulls) { VecUtils.copyNulls(out, src, numRows) } else { out.putNotNulls(0, numRows) }
      var i = 0
      while (i < numRows) {
        if (!hasNulls || !out.isNullAt(i)) { out.putBoolean(i, !src.getBoolean(i)) }
        i += 1
      }
      ColResult.own(out)
    } finally {
      childRes.close()
    }
  }
}

// --- Comparison expressions ---

/**
 * Base class for binary comparisons (=, <, <=, >, >=).
 * [[inputType]] is the common type of the two operands (after implicit casts by Catalyst).
 * Result type is always [[BooleanType]].
 * Null propagation: if either input is null, result is null (SQL semantics).
 */
private[jvmvec] abstract class VecComparison extends VecExpression {

  val left: VecExpression
  val right: VecExpression
  val inputType: DataType

  override def dataType: DataType = BooleanType
  override def nullable: Boolean = left.nullable || right.nullable

  protected def cmpInt(l: Int, r: Int): Boolean
  protected def cmpLong(l: Long, r: Long): Boolean
  protected def cmpFloat(l: Float, r: Float): Boolean
  protected def cmpDouble(l: Double, r: Double): Boolean

  override final def eval(batch: ColumnarBatch, numRows: Int): ColResult = {
    val lRes = left.eval(batch, numRows)
    val rRes = try {
      right.eval(batch, numRows)
    } catch {
      case e: Exception => lRes.close(); throw e
    }
    try {
      val lCol = lRes.column
      val rCol = rRes.column
      val out = new OnHeapColumnVector(numRows, BooleanType)
      val hasNulls = !VecUtils.hasNoNulls(lCol, numRows) || !VecUtils.hasNoNulls(rCol, numRows)
      inputType match {
        case IntegerType =>
          var i = 0; while (i < numRows) {
            if (hasNulls && (lCol.isNullAt(i) || rCol.isNullAt(i))) { out.putNull(i) }
            else { out.putNotNull(i); out.putBoolean(i, cmpInt(lCol.getInt(i), rCol.getInt(i))) }
            i += 1
          }
        case LongType =>
          var i = 0; while (i < numRows) {
            if (hasNulls && (lCol.isNullAt(i) || rCol.isNullAt(i))) { out.putNull(i) }
            else {
              out.putNotNull(i); out.putBoolean(i, cmpLong(lCol.getLong(i), rCol.getLong(i)))
            }
            i += 1
          }
        case FloatType =>
          var i = 0; while (i < numRows) {
            if (hasNulls && (lCol.isNullAt(i) || rCol.isNullAt(i))) { out.putNull(i) }
            else {
              out.putNotNull(i); out.putBoolean(i, cmpFloat(lCol.getFloat(i), rCol.getFloat(i)))
            }
            i += 1
          }
        case DoubleType =>
          var i = 0; while (i < numRows) {
            if (hasNulls && (lCol.isNullAt(i) || rCol.isNullAt(i))) { out.putNull(i) }
            else {
              out.putNotNull(i)
              out.putBoolean(i, cmpDouble(lCol.getDouble(i), rCol.getDouble(i)))
            }
            i += 1
          }
        // BooleanType, ByteType, ShortType: compare via cmpInt after widening
        case BooleanType =>
          var i = 0; while (i < numRows) {
            if (hasNulls && (lCol.isNullAt(i) || rCol.isNullAt(i))) { out.putNull(i) }
            else {
              out.putNotNull(i)
              out.putBoolean(i,
                cmpInt(if (lCol.getBoolean(i)) 1 else 0, if (rCol.getBoolean(i)) 1 else 0))
            }
            i += 1
          }
        case ByteType =>
          var i = 0; while (i < numRows) {
            if (hasNulls && (lCol.isNullAt(i) || rCol.isNullAt(i))) { out.putNull(i) }
            else {
              out.putNotNull(i)
              out.putBoolean(i, cmpInt(lCol.getByte(i).toInt, rCol.getByte(i).toInt))
            }
            i += 1
          }
        case ShortType =>
          var i = 0; while (i < numRows) {
            if (hasNulls && (lCol.isNullAt(i) || rCol.isNullAt(i))) { out.putNull(i) }
            else {
              out.putNotNull(i)
              out.putBoolean(i, cmpInt(lCol.getShort(i).toInt, rCol.getShort(i).toInt))
            }
            i += 1
          }
        // DateType is stored as int (days since epoch)
        case DateType =>
          var i = 0; while (i < numRows) {
            if (hasNulls && (lCol.isNullAt(i) || rCol.isNullAt(i))) { out.putNull(i) }
            else { out.putNotNull(i); out.putBoolean(i, cmpInt(lCol.getInt(i), rCol.getInt(i))) }
            i += 1
          }
        // TimestampType is stored as long (microseconds since epoch)
        case TimestampType =>
          var i = 0; while (i < numRows) {
            if (hasNulls && (lCol.isNullAt(i) || rCol.isNullAt(i))) { out.putNull(i) }
            else {
              out.putNotNull(i); out.putBoolean(i, cmpLong(lCol.getLong(i), rCol.getLong(i)))
            }
            i += 1
          }
        case other =>
          throw new UnsupportedOperationException(s"VecComparison: unsupported type $other")
      }
      ColResult.own(out)
    } finally {
      lRes.close(); rRes.close()
    }
  }
}

final case class VecEqualTo(left: VecExpression, right: VecExpression, inputType: DataType)
    extends VecComparison {
  override protected def cmpInt(l: Int, r: Int): Boolean = l == r
  override protected def cmpLong(l: Long, r: Long): Boolean = l == r
  override protected def cmpFloat(l: Float, r: Float): Boolean = l == r
  override protected def cmpDouble(l: Double, r: Double): Boolean = l == r
}

final case class VecLessThan(left: VecExpression, right: VecExpression, inputType: DataType)
    extends VecComparison {
  override protected def cmpInt(l: Int, r: Int): Boolean = l < r
  override protected def cmpLong(l: Long, r: Long): Boolean = l < r
  override protected def cmpFloat(l: Float, r: Float): Boolean = l < r
  override protected def cmpDouble(l: Double, r: Double): Boolean = l < r
}

final case class VecLessThanOrEqual(
    left: VecExpression,
    right: VecExpression,
    inputType: DataType)
    extends VecComparison {
  override protected def cmpInt(l: Int, r: Int): Boolean = l <= r
  override protected def cmpLong(l: Long, r: Long): Boolean = l <= r
  override protected def cmpFloat(l: Float, r: Float): Boolean = l <= r
  override protected def cmpDouble(l: Double, r: Double): Boolean = l <= r
}

final case class VecGreaterThan(left: VecExpression, right: VecExpression, inputType: DataType)
    extends VecComparison {
  override protected def cmpInt(l: Int, r: Int): Boolean = l > r
  override protected def cmpLong(l: Long, r: Long): Boolean = l > r
  override protected def cmpFloat(l: Float, r: Float): Boolean = l > r
  override protected def cmpDouble(l: Double, r: Double): Boolean = l > r
}

final case class VecGreaterThanOrEqual(
    left: VecExpression,
    right: VecExpression,
    inputType: DataType)
    extends VecComparison {
  override protected def cmpInt(l: Int, r: Int): Boolean = l >= r
  override protected def cmpLong(l: Long, r: Long): Boolean = l >= r
  override protected def cmpFloat(l: Float, r: Float): Boolean = l >= r
  override protected def cmpDouble(l: Double, r: Double): Boolean = l >= r
}

// --- Type cast ---

/**
 * Simple numeric cast (no ANSI overflow checks; no NaN/Inf promotion).
 * Supports casts within {Int, Long, Float, Double}.
 */
final case class VecCast(child: VecExpression, dataType: DataType) extends VecExpression {
  override def nullable: Boolean = child.nullable

  override def eval(batch: ColumnarBatch, numRows: Int): ColResult = {
    val childRes = child.eval(batch, numRows)
    val srcType = child.dataType
    // Identity cast: pass through WITHOUT entering the try/finally so childRes is NOT closed.
    if (srcType == dataType) { return childRes }
    try {
      val src = childRes.column

      val out = new OnHeapColumnVector(numRows, dataType)
      val hasNulls = !VecUtils.hasNoNulls(src, numRows)
      if (hasNulls) { VecUtils.copyNulls(out, src, numRows) } else { out.putNotNulls(0, numRows) }

      (srcType, dataType) match {
        case (IntegerType, LongType) =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putLong(i, src.getInt(i).toLong); i += 1
          }
        case (IntegerType, FloatType) =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putFloat(i, src.getInt(i).toFloat); i += 1
          }
        case (IntegerType, DoubleType) =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putDouble(i, src.getInt(i).toDouble); i += 1
          }
        case (LongType, IntegerType) =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putInt(i, src.getLong(i).toInt); i += 1
          }
        case (LongType, FloatType) =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putFloat(i, src.getLong(i).toFloat); i += 1
          }
        case (LongType, DoubleType) =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putDouble(i, src.getLong(i).toDouble); i += 1
          }
        case (FloatType, DoubleType) =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putDouble(i, src.getFloat(i).toDouble); i += 1
          }
        case (FloatType, IntegerType) =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putInt(i, src.getFloat(i).toInt); i += 1
          }
        case (FloatType, LongType) =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putLong(i, src.getFloat(i).toLong); i += 1
          }
        case (DoubleType, FloatType) =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putFloat(i, src.getDouble(i).toFloat); i += 1
          }
        case (DoubleType, IntegerType) =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putInt(i, src.getDouble(i).toInt); i += 1
          }
        case (DoubleType, LongType) =>
          var i = 0; while (i < numRows) {
            if (!hasNulls || !out.isNullAt(i)) out.putLong(i, src.getDouble(i).toLong); i += 1
          }
        case (from, to) =>
          throw new UnsupportedOperationException(s"VecCast: unsupported $from -> $to")
      }
      ColResult.own(out)
    } finally {
      childRes.close()
    }
  }
}
