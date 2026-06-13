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

import org.apache.spark.SparkFunSuite
import org.apache.spark.sql.functions._
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.test.SharedSparkSession
import org.apache.spark.sql.types._
import org.apache.spark.sql.{DataFrame, Row, SparkSession}

/**
 * End-to-end correctness tests for [[VecProjectExec]] / [[VecFilterExec]].
 *
 * Each test:
 *   1. Creates a [[DataFrame]] with known values.
 *   2. Runs the same query both with and without the vectorized rule.
 *   3. Compares results and (for the vectorized path) asserts the correct physical plan node.
 *
 * The vectorized rule ([[JvmVecSessionExtension]]) is auto-loaded via ServiceLoader.
 * It is enabled on the Vec session by setting `spark.sql.jvmVectorized.execution.enabled=true`.
 */
class VecProjectFilterSuite extends SparkFunSuite with SharedSparkSession {

  /**
   * A SparkSession with JVM-vectorized Project/Filter enabled.
   * The [[JvmVecSessionExtension]] is auto-loaded via ServiceLoader, so we only need to flip
   * the runtime configuration switch.
   */
  private lazy val vecSpark: SparkSession = {
    SparkSession.builder()
      .config(spark.sparkContext.getConf)
      .config(SQLConf.WHOLESTAGE_CODEGEN_ENABLED.key, "false")
      .config(SQLConf.JVM_VECTORIZED_EXECUTION_ENABLED.key, "true")
      .getOrCreate()
  }

  // --- Helpers ---

  private val dfSchema = StructType(Seq(
    StructField("i", IntegerType),
    StructField("l", LongType),
    StructField("d", DoubleType)))

  /** Create a DataFrame in the given session from a sequence of (Int, Long, Double) tuples. */
  private def mkDf(sess: SparkSession, rows: Seq[(Int, Long, Double)]): DataFrame = {
    val rdd = sess.sparkContext.parallelize(rows.map { case (i, l, d) => Row(i, l, d) })
    sess.createDataFrame(rdd, dfSchema)
  }

  private def mkCpuDf(rows: Seq[(Int, Long, Double)]): DataFrame = mkDf(spark, rows)
  private def mkVecDf(rows: Seq[(Int, Long, Double)]): DataFrame = mkDf(vecSpark, rows)

  /** Compare CPU and vectorized results for a DataFrame transformation. */
  private def assertVecMatchesCpu(
      rows: Seq[(Int, Long, Double)],
      transform: DataFrame => DataFrame): Unit = {
    val cpuRows = transform(mkCpuDf(rows)).collect().sortBy(_.toString)
    val vecRows = transform(mkVecDf(rows)).collect().sortBy(_.toString)
    assert(cpuRows.length == vecRows.length,
      s"row count mismatch: cpu=${cpuRows.length} vec=${vecRows.length}")
    cpuRows.zip(vecRows).foreach { case (c, v) =>
      assert(c == v, s"row mismatch:\n  cpu: $c\n  vec: $v")
    }
  }

  /** Assert that the physical plan of `df` contains a [[VecProjectExec]] or [[VecFilterExec]]. */
  private def assertContainsVecNode(df: DataFrame): Unit = {
    val planStr = df.queryExecution.executedPlan.toString
    assert(
      planStr.contains("VecProjectExec") || planStr.contains("VecFilterExec"),
      s"Expected a Vec node in plan:\n$planStr")
  }

  /** Create a DataFrame in the Vec session. */
  private def vecDf(rows: Seq[(Int, Long, Double)]): DataFrame = mkVecDf(rows)

  // --- Project tests ---

  test("project: pass-through columns (no computation)") {
    val rows = (1 to 100).map(i => (i, i.toLong * 2, i.toDouble * 3.14))
    assertVecMatchesCpu(rows, _.select("i", "l"))
  }

  test("project: integer addition") {
    val rows = (1 to 50).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, df => df.select((col("i") + 10).alias("result")))
  }

  test("project: long multiplication") {
    val rows = (1 to 50).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, df => df.select((col("l") * 3L).alias("result")))
  }

  test("project: double subtraction") {
    val rows = (1 to 30).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, df => df.select((col("d") - 1.5).alias("result")))
  }

  test("project: compound arithmetic expression") {
    val rows = (1 to 40).map(i => (i, i.toLong * 10, i.toDouble))
    assertVecMatchesCpu(rows, df => df.select(
      ((col("i") + col("i")) * 2).cast(LongType).alias("result")))
  }

  test("project: multiple output columns") {
    val rows = (1 to 20).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, df => df.select(
      (col("i") + 1).alias("ip1"),
      (col("l") * 2L).alias("l2"),
      (col("d") - 0.5).alias("dm")))
  }

  test("project: unary negate") {
    val rows = (1 to 30).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, df => df.select((-col("i")).alias("neg")))
  }

  test("project: integer cast to long") {
    val rows = (1 to 30).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, df => df.select(col("i").cast(LongType).alias("il")))
  }

  test("project: double division") {
    val rows = (1 to 30).map(i => (i, i.toLong, i.toDouble * 3.0))
    assertVecMatchesCpu(rows, df => df.select((col("d") / 3.0).alias("result")))
  }

  test("project: integer column division (promoted to double)") {
    val rows = (1 to 50).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, df => df.select((col("i") / 2).alias("result")))
  }

  test("project: compound expression with division") {
    val rows = (1 to 30).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, df => df.select(((col("i") + col("i")) / 3.0).alias("result")))
  }

  // --- Filter tests ---

  test("filter: integer greater-than") {
    val rows = (1 to 100).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, _.filter(col("i") > 50))
  }

  test("filter: long less-than") {
    val rows = (1 to 100).map(i => (i, i.toLong * 2, i.toDouble))
    assertVecMatchesCpu(rows, _.filter(col("l") < 80L))
  }

  test("filter: double equal-to (exact match)") {
    val rows = (1 to 20).map(i => (i, i.toLong, i.toDouble * 2.0))
    assertVecMatchesCpu(rows, _.filter(col("d") === 10.0))
  }

  test("filter: AND of two conditions") {
    val rows = (1 to 100).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, _.filter(col("i") > 20 && col("i") < 80))
  }

  test("filter: predicate with division") {
    val rows = (1 to 100).map(i => (i, i.toLong, i.toDouble * 10.0))
    assertVecMatchesCpu(rows, _.filter((col("d") / 2.0) > 25.0))
  }

  test("filter: OR of two conditions") {
    val rows = (1 to 100).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, _.filter(col("i") <= 10 || col("i") >= 90))
  }

  test("filter: all rows pass (allTrue fast path)") {
    val rows = (1 to 50).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, _.filter(col("i") > 0))
  }

  test("filter: no rows pass (allFalse)") {
    val rows = (1 to 50).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, _.filter(col("i") > 1000))
  }

  test("filter: empty input") {
    val rows = Seq.empty[(Int, Long, Double)]
    assertVecMatchesCpu(rows, _.filter(col("i") > 5))
  }

  // --- Filter + Project combined ---

  test("filter then project") {
    val rows = (1 to 200).map(i => (i, i.toLong * 2, i.toDouble))
    assertVecMatchesCpu(rows, df =>
      df.filter(col("i") > 100).select((col("i") * 2).alias("result")))
  }

  test("project then filter") {
    val rows = (1 to 100).map(i => (i, i.toLong, i.toDouble))
    assertVecMatchesCpu(rows, df =>
      df.select((col("i") + 5).alias("ip5"), col("l"))
        .filter(col("ip5") > 50))
  }

  // --- Null handling ---

  test("filter: IsNull and IsNotNull") {
    // Build a DataFrame with explicit nulls using nullable schema
    val schema = StructType(Seq(
      StructField("i", IntegerType, nullable = true),
      StructField("l", LongType, nullable = true)))
    val rowData = Seq(
      org.apache.spark.sql.Row(1, 10L),
      org.apache.spark.sql.Row(null, 20L),
      org.apache.spark.sql.Row(3, null),
      org.apache.spark.sql.Row(null, null))
    val rdd = spark.sparkContext.parallelize(rowData)
    val cpuDf = spark.createDataFrame(rdd, schema)
    val vecDf2 = vecSpark.createDataFrame(rdd, schema)

    val cpuIsNull = cpuDf.filter(col("i").isNull).collect().sortBy(_.toString)
    val vecIsNull = vecDf2.filter(col("i").isNull).collect().sortBy(_.toString)
    assert(cpuIsNull.toSeq == vecIsNull.toSeq, "isNull filter mismatch")

    val cpuNotNull = cpuDf.filter(col("l").isNotNull).collect().sortBy(_.toString)
    val vecNotNull = vecDf2.filter(col("l").isNotNull).collect().sortBy(_.toString)
    assert(cpuNotNull.toSeq == vecNotNull.toSeq, "isNotNull filter mismatch")
  }

  // --- Vec node presence check ---

  test("vec plan contains VecFilterExec when rule applies") {
    val df = vecDf((1 to 10).map(i => (i, i.toLong, i.toDouble)))
    assertContainsVecNode(df.filter(col("i") > 5))
  }

  test("vec plan contains VecProjectExec when rule applies") {
    val df = vecDf((1 to 10).map(i => (i, i.toLong, i.toDouble)))
    assertContainsVecNode(df.select((col("i") + 1).alias("r")))
  }

  test("vec plan contains VecProjectExec with division") {
    val df = vecDf((1 to 10).map(i => (i, i.toLong, i.toDouble)))
    assertContainsVecNode(df.select((col("d") / 3.0).alias("r")))
  }

  test("cpu plan does NOT contain Vec nodes without rule") {
    val rows = (1 to 10).map(i => (i, i.toLong, i.toDouble))
    val df = mkCpuDf(rows)
    val planStr = df.filter(col("i") > 5).queryExecution.executedPlan.toString
    assert(!planStr.contains("VecFilterExec"), s"Unexpected Vec node in CPU plan:\n$planStr")
  }

  // --- Mixed-type (String + numeric) tests ---

  private val mixedSchema = StructType(Seq(
    StructField("id", IntegerType),
    StructField("name", StringType),
    StructField("score", DoubleType)))

  private def mkMixedDf(sess: SparkSession, rows: Seq[(Int, String, Double)]): DataFrame = {
    val rdd = spark.sparkContext.parallelize(rows.map { case (i, s, d) => Row(i, s, d) })
    sess.createDataFrame(rdd, mixedSchema)
  }

  test("filter: numeric predicate with string output columns") {
    val rows = (1 to 20).map(i => (i, s"name_$i", i.toDouble * 1.5))
    val cpuDf = mkMixedDf(spark, rows)
    val vecDf2 = mkMixedDf(vecSpark, rows)
    val cpu = cpuDf.filter(col("id") > 10).collect().sortBy(_.toString)
    val vec = vecDf2.filter(col("id") > 10).collect().sortBy(_.toString)
    assert(cpu.length == vec.length, s"row count mismatch: cpu=${cpu.length} vec=${vec.length}")
    cpu.zip(vec).foreach { case (c, v) => assert(c == v, s"row mismatch:\n  cpu: $c\n  vec: $v") }
    val planStr = vecDf2.filter(col("id") > 10).queryExecution.executedPlan.toString
    assert(planStr.contains("VecFilterExec"),
      s"Expected VecFilterExec in plan:\n$planStr")
  }

  test("filter: all rows pass with string columns (allTrue fast path)") {
    val rows = (1 to 30).map(i => (i, s"row_$i", i.toDouble))
    val cpuDf = mkMixedDf(spark, rows)
    val vecDf2 = mkMixedDf(vecSpark, rows)
    val cpu = cpuDf.filter(col("id") > 0).collect().sortBy(_.toString)
    val vec = vecDf2.filter(col("id") > 0).collect().sortBy(_.toString)
    assert(cpu.toSeq == vec.toSeq, "allTrue fast path mismatch with strings")
  }

  test("filter: no rows pass with string columns (allFalse)") {
    val rows = (1 to 10).map(i => (i, s"r$i", i.toDouble))
    val cpuDf = mkMixedDf(spark, rows)
    val vecDf2 = mkMixedDf(vecSpark, rows)
    val cpu = cpuDf.filter(col("id") > 9999).collect()
    val vec = vecDf2.filter(col("id") > 9999).collect()
    assert(cpu.isEmpty && vec.isEmpty, "allFalse: expected empty results with strings")
  }

  test("project: pass-through of mixed-type columns (string + numeric)") {
    val rows = (1 to 15).map(i => (i, s"item_$i", i.toDouble))
    val cpuDf = mkMixedDf(spark, rows)
    val vecDf2 = mkMixedDf(vecSpark, rows)
    val cpu = cpuDf.select("id", "name").collect().sortBy(_.toString)
    val vec = vecDf2.select("id", "name").collect().sortBy(_.toString)
    assert(cpu.toSeq == vec.toSeq, "mixed-type pass-through project mismatch")
    val planStr = vecDf2.select("id", "name").queryExecution.executedPlan.toString
    assert(planStr.contains("VecProjectExec"),
      s"Expected VecProjectExec in plan:\n$planStr")
  }

  test("filter: IsNull on string column") {
    val schema = StructType(Seq(
      StructField("id", IntegerType, nullable = true),
      StructField("name", StringType, nullable = true)))
    val rowData = Seq(
      Row(1, "alice"),
      Row(2, null),
      Row(3, "charlie"),
      Row(null, null))
    val rdd = spark.sparkContext.parallelize(rowData)
    val cpuDf = spark.createDataFrame(rdd, schema)
    val vecDf2 = vecSpark.createDataFrame(rdd, schema)

    val cpuNull = cpuDf.filter(col("name").isNull).collect().sortBy(_.toString)
    val vecNull = vecDf2.filter(col("name").isNull).collect().sortBy(_.toString)
    assert(cpuNull.toSeq == vecNull.toSeq, "IsNull on string column mismatch")

    val cpuNotNull = cpuDf.filter(col("name").isNotNull).collect().sortBy(_.toString)
    val vecNotNull = vecDf2.filter(col("name").isNotNull).collect().sortBy(_.toString)
    assert(cpuNotNull.toSeq == vecNotNull.toSeq, "IsNotNull on string column mismatch")
  }

  test("filter: unsupported type (ArrayType) falls back to CPU") {
    val schema = StructType(Seq(
      StructField("id", IntegerType),
      StructField("tags", ArrayType(StringType))))
    val rowData = Seq(
      Row(1, Seq("a", "b")),
      Row(2, Seq("c")))
    val rdd = spark.sparkContext.parallelize(rowData)
    val vecDf2 = vecSpark.createDataFrame(rdd, schema)
    val planStr = vecDf2.filter(col("id") > 0).queryExecution.executedPlan.toString
    assert(!planStr.contains("VecFilterExec"),
      s"VecFilterExec should NOT appear for ArrayType table:\n$planStr")
  }
}
