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
import org.apache.spark.sql.catalyst.expressions.{Attribute, NamedExpression, SortOrder}
import org.apache.spark.sql.catalyst.plans.physical.Partitioning
import org.apache.spark.sql.execution.{SparkPlan, UnaryExecNode}
import org.apache.spark.sql.execution.metric.SQLMetrics
import org.apache.spark.sql.execution.vectorized.OnHeapColumnVector
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector}

/**
 * Columnar Project operator for simple numeric types.
 *
 * Replaces [[org.apache.spark.sql.execution.ProjectExec]] when all expressions in the project
 * list can be translated to [[VecExpression]]s by [[VecColumnarRule]].
 *
 * Execution model:
 *   - Child must output [[ColumnarBatch]]es (supportsColumnar = true).
 *   - Each input batch is projected in a tight per-column loop over primitive arrays.
 *   - [[BorrowedCol]] results (bare BoundReference pass-throughs) are copied into newly
 *     allocated [[OnHeapColumnVector]]s so the output batch fully owns all its columns.
 *   - [[OwnedCol]] results (computed columns) are transferred directly into the output batch.
 *
 * Lifecycle:
 *   - Input batches are consumed and closed by this operator after projection.
 *   - Output batches own all their column vectors; closing the batch closes the vectors.
 */
case class VecProjectExec(
    projectList: Seq[NamedExpression],
    child: SparkPlan,
    vecExprs: Seq[VecExpression])
    extends UnaryExecNode {

  override def output: Seq[Attribute] = projectList.map(_.toAttribute)
  override def supportsColumnar: Boolean = true

  override def outputPartitioning: Partitioning = child.outputPartitioning
  override def outputOrdering: Seq[SortOrder] = child.outputOrdering

  override lazy val metrics = Map(
    "numOutputRows" -> SQLMetrics.createMetric(sparkContext, "number of output rows"),
    "numOutputBatches" -> SQLMetrics.createMetric(sparkContext, "number of output batches"))

  override protected def doExecute(): RDD[InternalRow] =
    throw new UnsupportedOperationException(
      "VecProjectExec requires columnar execution; wrap with ColumnarToRowExec")

  override def doExecuteColumnar(): RDD[ColumnarBatch] = {
    val numOutputRows = longMetric("numOutputRows")
    val numOutputBatches = longMetric("numOutputBatches")
    // Capture for executor serialization (vecExprs is already serializable)
    val localExprs = vecExprs

    child.executeColumnar().mapPartitions { batches =>
      batches.map { inputBatch =>
        val numRows = inputBatch.numRows()
        val outCols = try {
          projectBatch(inputBatch, numRows, localExprs)
        } catch {
          case e: Throwable =>
            inputBatch.close()
            throw e
        }
        val outBatch = new ColumnarBatch(outCols, numRows)
        inputBatch.close()
        numOutputBatches += 1
        numOutputRows += numRows
        outBatch
      }
    }
  }

  override protected def withNewChildInternal(newChild: SparkPlan): VecProjectExec =
    copy(child = newChild)

  // --- Helpers ---

  /**
   * Evaluate all [[VecExpression]]s and return an array of output columns, each owned by the
   * caller.  On exception, any columns allocated so far are closed before re-throwing.
   */
  private def projectBatch(
      inputBatch: ColumnarBatch,
      numRows: Int,
      exprs: Seq[VecExpression]): Array[ColumnVector] = {
    val outCols = new Array[ColumnVector](exprs.length)
    var idx = 0
    try {
      while (idx < exprs.length) {
        val result = exprs(idx).eval(inputBatch, numRows)
        outCols(idx) = result match {
          case b: BorrowedCol =>
            // BoundReference: copy into a new owned column so the output batch fully
            // owns all its vectors.  close() on BorrowedCol is a no-op.
            val copy = copyColumn(b.column, exprs(idx).dataType, numRows)
            b.close()
            copy
          case o: OwnedCol =>
            // Transfer ownership: do NOT call o.close() - the ColumnarBatch will close it.
            o.vec
        }
        idx += 1
      }
    } catch {
      case e: Exception =>
        // Close any vectors we've already placed into outCols to avoid leaks.
        var j = 0; while (j < idx) { if (outCols(j) != null) outCols(j).close(); j += 1 }
        throw e
    }
    outCols
  }

  /**
   * Deep-copy a [[ColumnVector]] (read via the abstract API) into a fresh
   * [[OnHeapColumnVector]].  Both null bitmap and data are copied.
   */
  private def copyColumn(src: ColumnVector, dt: DataType, numRows: Int): OnHeapColumnVector = {
    val dst = new OnHeapColumnVector(numRows, dt)
    VecUtils.copyNulls(dst, src, numRows)
    // Copy non-null data (we copy all positions; null positions are harmless dummy values)
    VecUtils.copyData(src, dst, numRows, dt)
    dst
  }
}
