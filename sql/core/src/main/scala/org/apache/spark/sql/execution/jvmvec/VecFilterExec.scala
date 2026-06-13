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

import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, Expression, SortOrder}
import org.apache.spark.sql.catalyst.plans.physical.Partitioning
import org.apache.spark.sql.execution.{SparkPlan, UnaryExecNode}
import org.apache.spark.sql.execution.metric.SQLMetrics
import org.apache.spark.sql.execution.vectorized.OnHeapColumnVector
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector}

/**
 * Columnar Filter operator for simple numeric types.
 *
 * Replaces [[org.apache.spark.sql.execution.FilterExec]] when the filter condition can be
 * translated to a [[VecExpression]] by [[VecColumnarRule]].
 *
 * Algorithm (three phases per batch):
 *   1. Evaluate the condition expression over the whole batch -> boolean column (mask).
 *   2. Count selected rows and build a selection-index array.
 *   3. Compact each input column using the selection array -> output batch.
 *
 * Optimizations:
 *   - If all rows pass (allTrue), return the input batch unchanged (zero allocation).
 *   - If no rows pass (allFalse), return an empty batch with 0 rows.
 *   - The selection array is allocated once per batch and reused for all columns.
 *
 * Ownership:
 *   - The input batch is closed by this operator unless it is returned unchanged in the
 *     allTrue fast path (ownership is transferred to the downstream operator).
 *   - Output batches (when compaction occurs) own their columns; closing the batch frees them.
 */
case class VecFilterExec(
    condition: Expression,
    child: SparkPlan,
    vecCondition: VecExpression)
    extends UnaryExecNode {

  override def output: Seq[Attribute] = child.output
  override def supportsColumnar: Boolean = true

  override def outputPartitioning: Partitioning = child.outputPartitioning
  override def outputOrdering: Seq[SortOrder] = child.outputOrdering

  override lazy val metrics = Map(
    "numOutputRows" -> SQLMetrics.createMetric(sparkContext, "number of output rows"),
    "numOutputBatches" -> SQLMetrics.createMetric(sparkContext, "number of output batches"),
    "numInputRows" -> SQLMetrics.createMetric(sparkContext, "number of input rows"))

  override protected def doExecute(): RDD[InternalRow] =
    throw new UnsupportedOperationException(
      "VecFilterExec requires columnar execution; wrap with ColumnarToRowExec")

  override def doExecuteColumnar(): RDD[ColumnarBatch] = {
    val numOutputRows = longMetric("numOutputRows")
    val numOutputBatches = longMetric("numOutputBatches")
    val numInputRows = longMetric("numInputRows")
    val localCond = vecCondition
    val outputSchema = output.map(_.dataType).toArray

    child.executeColumnar().mapPartitions { batches =>
      batches.flatMap { inputBatch =>
        val numRows = inputBatch.numRows()
        numInputRows += numRows

        // Close the input batch unless it is passed through untouched in the allTrue fast path.
        var closeInputBatch = true

        // Phase 1: evaluate condition -> boolean mask column
        val maskResult = try {
          localCond.eval(inputBatch, numRows)
        } catch {
          case e: Throwable =>
            inputBatch.close()
            throw e
        }
        try {
          val maskCol = maskResult.column

          // Phase 2: count selected rows and build selection array
          var allTrue = true
          var selCount = 0
          val selIdx = new Array[Int](numRows) // worst case: all rows selected
          var i = 0
          while (i < numRows) {
            val selected = !maskCol.isNullAt(i) && maskCol.getBoolean(i)
            if (!selected) { allTrue = false }
            if (selected) { selIdx(selCount) = i; selCount += 1 }
            i += 1
          }

          if (selCount == 0) {
            // No rows pass: emit nothing (flatMap with empty iterator)
            Iterator.empty
          } else if (allTrue) {
            // All rows pass: return input batch unchanged (zero allocation, zero copy).
            // Ownership transfers to the downstream operator, so do not close it here.
            closeInputBatch = false
            numOutputBatches += 1
            numOutputRows += numRows
            Iterator.single(inputBatch)
          } else {
            // Phase 3: compact all columns using the selection array
            val outCols = compactColumns(inputBatch, outputSchema, selIdx, selCount)
            val outBatch = new ColumnarBatch(outCols, selCount)
            numOutputBatches += 1
            numOutputRows += selCount
            Iterator.single(outBatch)
          }
        } finally {
          maskResult.close()
          if (closeInputBatch) {
            inputBatch.close()
          }
        }
      }
    }
  }

  override protected def withNewChildInternal(newChild: SparkPlan): VecFilterExec =
    copy(child = newChild)

  // --- Compact (gather) ---

  /**
   * Gather selected rows from each input column into fresh [[OnHeapColumnVector]]s.
   * `selIdx(0..selCount-1)` contains the row indices to keep, in order.
   */
  private def compactColumns(
      inputBatch: ColumnarBatch,
      schema: Array[DataType],
      selIdx: Array[Int],
      selCount: Int): Array[ColumnVector] = {
    val numCols = inputBatch.numCols()
    val outCols = new Array[ColumnVector](numCols)
    var colIdx = 0
    try {
      while (colIdx < numCols) {
        val srcCol = inputBatch.column(colIdx)
        val dt = schema(colIdx)
        outCols(colIdx) = gatherColumn(srcCol, dt, selIdx, selCount)
        colIdx += 1
      }
    } catch {
      case e: Exception =>
        var j = 0; while (j < colIdx) { if (outCols(j) != null) outCols(j).close(); j += 1 }
        throw e
    }
    outCols
  }

  /**
   * Gather `selCount` rows (at indices given by `selIdx`) from `src` into a new
   * [[OnHeapColumnVector]] of size `selCount`.
   */
  private def gatherColumn(
      src: ColumnVector,
      dt: DataType,
      selIdx: Array[Int],
      selCount: Int): OnHeapColumnVector = {
    val dst = new OnHeapColumnVector(selCount, dt)
    gatherNulls(dst, src, selIdx, selCount)
    gatherData(dst, src, dt, selIdx, selCount)
    dst
  }

  private def gatherNulls(
      dst: OnHeapColumnVector,
      src: ColumnVector,
      selIdx: Array[Int],
      selCount: Int): Unit = {
    var hasAnyNull = false
    var out = 0
    while (out < selCount) {
      if (src.isNullAt(selIdx(out))) {
        dst.putNull(out)
        hasAnyNull = true
      } else {
        dst.putNotNull(out)
      }
      out += 1
    }
    if (!hasAnyNull) {
      // Re-mark all as not-null to ensure numNulls stays at 0 (for hasNoNulls fast path)
      dst.putNotNulls(0, selCount)
    }
  }

  private def gatherData(
      dst: OnHeapColumnVector,
      src: ColumnVector,
      dt: DataType,
      selIdx: Array[Int],
      selCount: Int): Unit = {
    import org.apache.spark.sql.types._
    dt match {
      case BooleanType =>
        var out = 0; while (out < selCount) {
          dst.putBoolean(out, src.getBoolean(selIdx(out))); out += 1
        }
      case ByteType =>
        var out = 0; while (out < selCount) {
          dst.putByte(out, src.getByte(selIdx(out))); out += 1
        }
      case ShortType =>
        var out = 0; while (out < selCount) {
          dst.putShort(out, src.getShort(selIdx(out))); out += 1
        }
      case IntegerType | DateType =>
        var out = 0; while (out < selCount) {
          dst.putInt(out, src.getInt(selIdx(out))); out += 1
        }
      case LongType | TimestampType =>
        var out = 0; while (out < selCount) {
          dst.putLong(out, src.getLong(selIdx(out))); out += 1
        }
      case FloatType =>
        var out = 0; while (out < selCount) {
          dst.putFloat(out, src.getFloat(selIdx(out))); out += 1
        }
      case DoubleType =>
        var out = 0; while (out < selCount) {
          dst.putDouble(out, src.getDouble(selIdx(out))); out += 1
        }
      case StringType =>
        var out = 0; while (out < selCount) {
          if (!src.isNullAt(selIdx(out))) {
            dst.putByteArray(out, src.getUTF8String(selIdx(out)).getBytes)
          }
          out += 1
        }
      case BinaryType =>
        var out = 0; while (out < selCount) {
          if (!src.isNullAt(selIdx(out))) { dst.putByteArray(out, src.getBinary(selIdx(out))) }
          out += 1
        }
      case d: DecimalType =>
        var out = 0; while (out < selCount) {
          if (!src.isNullAt(selIdx(out))) {
            dst.putDecimal(
              out, src.getDecimal(selIdx(out), d.precision, d.scale), d.precision)
          }
          out += 1
        }
      case other =>
        throw new UnsupportedOperationException(s"VecFilterExec: unsupported type $other")
    }
  }
}
