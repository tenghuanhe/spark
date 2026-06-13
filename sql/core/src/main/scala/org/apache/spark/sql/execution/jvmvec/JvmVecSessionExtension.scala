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

import org.apache.spark.sql.{SparkSessionExtensions, SparkSessionExtensionsProvider}

/**
 * A [[SparkSessionExtensionsProvider]] that registers the JVM-vectorized columnar rule.
 *
 * This extension is auto-discovered via the Java [[java.util.ServiceLoader]] mechanism, so
 * every SparkSession loads it by default.  The rule itself checks
 * [[org.apache.spark.sql.internal.SQLConf.JVM_VECTORIZED_EXECUTION_ENABLED]] at planning time,
 * which allows users to enable/disable the vectorized Project/Filter execution with a single
 * runtime configuration switch (e.g. `SET spark.sql.jvmVectorized.execution.enabled=true;`).
 */
class JvmVecSessionExtension extends SparkSessionExtensionsProvider {
  override def apply(extensions: SparkSessionExtensions): Unit = {
    extensions.injectColumnar(_ => new VecColumnarRule)
  }
}
