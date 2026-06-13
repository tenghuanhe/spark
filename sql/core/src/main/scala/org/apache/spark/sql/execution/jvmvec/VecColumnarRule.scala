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

import org.apache.spark.sql.SparkSessionExtensions
import org.apache.spark.sql.catalyst.expressions._
import org.apache.spark.sql.catalyst.rules.Rule
import org.apache.spark.sql.execution.{FilterExec, ProjectExec, SparkPlan}
import org.apache.spark.sql.execution.ColumnarRule
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types._

/**
 * A [[ColumnarRule]] that replaces [[ProjectExec]] and [[FilterExec]] nodes with their
 * columnar counterparts ([[VecProjectExec]] / [[VecFilterExec]]) when all expressions in the
 * node can be translated to [[VecExpression]]s.
 *
 * Scope (supported):
 *   - Filter / project expression types (computed): Boolean, Byte, Short, Int, Long, Float,
 *     Double (arithmetic), plus Date/Timestamp (comparisons only)
 *   - Filter / project output column types (pass-through): additionally String, Binary,
 *     Decimal (gathered / copied without modification)
 *   - Expressions: BoundReference, Literal, Alias, Add, Subtract, Multiply, Divide,
 *                  UnaryMinus, EqualTo, LessThan, LessThanOrEqual, GreaterThan,
 *                  GreaterThanOrEqual, And, Or, Not, IsNull, IsNotNull,
 *                  Cast (numeric widening/narrowing among {Int, Long, Float, Double})
 *   - IsNull / IsNotNull: child column may be any supported output type
 *   - Arithmetic: LEGACY eval mode only (no ANSI overflow checks)
 *
 * Scope (not supported - falls back to CPU):
 *   - Array, Map, Struct, interval types (output columns or expression operands)
 *   - Date/Timestamp arithmetic or casts
 *   - ANSI / TRY arithmetic eval modes
 *   - IntegralDivide, Remainder, integer division (complex null-propagation + overflow rules)
 *   - Aggregate, Sort, Join, Shuffle (out of scope for Project/Filter-only acceleration)
 *
 * Registration:
 * {{{
 *   spark.withExtensions(VecColumnarRule.injectExtension)
 * }}}
 *
 * For end-to-end use this rule is registered automatically by
 * [[JvmVecSessionExtension]] and is gated by
 * [[org.apache.spark.sql.internal.SQLConf.JVM_VECTORIZED_EXECUTION_ENABLED]].
 */
class VecColumnarRule extends ColumnarRule {

  override def preColumnarTransitions: Rule[SparkPlan] = { plan =>
    if (!SQLConf.get.jvmVectorizedExecutionEnabled) {
      plan
    } else {
      plan transformUp {
        // Bind expressions against child.output first; at planning time they are still
        // AttributeReference (binding is lazy, applied by each operator at execute() time).
        // We translate the bound form so translate() only ever sees BoundReference leaves.
        case filter: FilterExec =>
          val bound = BindReferences.bindReference(filter.condition, filter.child.output)
          // All output columns must have a type we can gather; if any column is unsupported
          // (e.g. ArrayType, MapType) fall back to the CPU filter.
          if (VecColumnarRule.canVectorizeExpr(bound) &&
              filter.output.forall(a => VecColumnarRule.outputTypeSupported(a.dataType))) {
            VecFilterExec(filter.condition, filter.child, VecColumnarRule.translate(bound))
          } else {
            filter
          }

        case project: ProjectExec =>
          val bound = project.projectList
            .map(e => BindReferences.bindReference(e, project.child.output))
          if (bound.forall(VecColumnarRule.canVectorizeExpr)) {
            VecProjectExec(project.projectList, project.child, bound.map(VecColumnarRule.translate))
          } else {
            project
          }
      }
    }
  }
}

object VecColumnarRule {

  /** Register this rule as a Spark extension. */
  def injectExtension(extensions: SparkSessionExtensions): Unit = {
    extensions.injectColumnar(_ => new VecColumnarRule)
  }

  // --- Eligibility check ---

  /**
   * Returns true if every expression in the plan node is supported by [[VecExpression]].
   * NOTE: plan.expressions are unbound at planning time; prefer [[canVectorizeExpr]] on
   * pre-bound expressions in production code paths.
   */
  def canVectorize(plan: SparkPlan): Boolean =
    plan.expressions.forall(exprSupported)

  /** Returns true if a single (already bound) expression is supported by [[VecExpression]]. */
  def canVectorizeExpr(expr: Expression): Boolean = exprSupported(expr)

  /**
   * Types supported for filter output columns and project pass-through columns.
   * Covers simple numeric/boolean types plus String, Binary, and Decimal (atomic types whose
   * values can be read/written via the abstract [[ColumnVector]] API).
   * Complex types (Array, Map, Struct, interval) are excluded.
   */
  def outputTypeSupported(dt: DataType): Boolean = dt match {
    case BooleanType | ByteType | ShortType | IntegerType | LongType |
         FloatType | DoubleType | DateType | TimestampType |
         StringType | BinaryType | _: DecimalType => true
    case _ => false
  }

  /**
   * Returns true if `expr` is a pure column pass-through (BoundReference or Alias wrapping
   * one) whose data type is supported for column-level copy/gather.
   * Such expressions require no computation and accept any supported output type.
   */
  private def isPureRef(expr: Expression): Boolean = expr match {
    case br: BoundReference => outputTypeSupported(br.dataType)
    case Alias(child, _) => isPureRef(child)
    case _ => false
  }

  /** Recursively check that an expression and all its children are supported. */
  private def exprSupported(expr: Expression): Boolean = {
    // Pure column references perform no computation; any supported output type is fine.
    if (isPureRef(expr)) return expr.dataType != NullType

    val selfOk = expr match {
      case _: BoundReference => true
      case l: Literal => simpleType(l.dataType)
      case _: Alias => true // delegates to child
      // Casts: only among {Int, Long, Float, Double} (matches VecCast support).
      case Cast(child, to, _, _) =>
        simpleType(child.dataType) && simpleType(to) && castSupported(child.dataType, to)

      // Arithmetic: only LEGACY eval mode (no overflow exceptions)
      case a: Add => a.evalMode == EvalMode.LEGACY && simpleType(a.dataType)
      case s: Subtract => s.evalMode == EvalMode.LEGACY && simpleType(s.dataType)
      case m: Multiply => m.evalMode == EvalMode.LEGACY && simpleType(m.dataType)
      case d: Divide => d.evalMode == EvalMode.LEGACY && simpleType(d.dataType)
      // UnaryMinus uses a boolean failOnError parameter (pre-EvalMode style)
      case u: UnaryMinus => !u.failOnError && simpleType(u.dataType)

      // Comparisons
      case _: EqualTo => true
      case _: LessThan => true
      case _: LessThanOrEqual => true
      case _: GreaterThan => true
      case _: GreaterThanOrEqual => true

      // Boolean logic
      case _: And => true
      case _: Or => true
      case _: Not => true
      case _: IsNull => true
      case _: IsNotNull => true

      // Everything else falls back to CPU
      case _ => false
    }
    selfOk && expr.dataType != NullType && {
      // IsNull / IsNotNull only read the null bitmap, so their child may be any non-null,
      // supported-output type (including String, Binary, Decimal).
      // All other computed expressions require simple-typed children.
      expr match {
        case _: IsNull | _: IsNotNull =>
          expr.children.forall(c => c.dataType != NullType && exprSupported(c))
        case _ =>
          expr.children.forall(c => simpleType(c.dataType) && exprSupported(c))
      }
    }
  }

  /** Only simple fixed-width numeric and boolean types. */
  def simpleType(dt: DataType): Boolean = dt match {
    case BooleanType | ByteType | ShortType | IntegerType | LongType |
         FloatType | DoubleType | DateType | TimestampType => true
    case _ => false
  }

  /** Returns true if VecCast supports the given source/target pair. */
  def castSupported(from: DataType, to: DataType): Boolean = (from, to) match {
    case (IntegerType, IntegerType | LongType | FloatType | DoubleType) => true
    case (LongType, LongType | IntegerType | FloatType | DoubleType) => true
    case (FloatType, FloatType | IntegerType | LongType | DoubleType) => true
    case (DoubleType, DoubleType | IntegerType | LongType | FloatType) => true
    case _ => false
  }

  // --- Catalyst -> VecExpression translation ---

  /**
   * Translate a Catalyst [[Expression]] (assumed to pass [[exprSupported]]) into a
   * [[VecExpression]].  The output of this translation is driver-side only; the resulting
   * [[VecExpression]] tree is serialized to executors as part of the RDD closure.
   */
  def translate(expr: Expression): VecExpression = expr match {

    case BoundReference(ordinal, dt, nullable) =>
      VecBoundReference(ordinal, dt, nullable)

    case Literal(value, dt) =>
      // Literals stored in Catalyst as boxed JVM types - unwrap to the right primitive.
      // Note: Literal.value for Int is java.lang.Integer, not scala.Int; the cast is safe.
      VecLiteral(value, dt)

    case Alias(child, name) =>
      VecAlias(translate(child), name)

    case Cast(child, toType, _, _) =>
      VecCast(translate(child), toType)

    // -- Arithmetic --

    case Add(l, r, _) =>
      VecAdd(translate(l), translate(r), expr.dataType)

    case Subtract(l, r, _) =>
      VecSubtract(translate(l), translate(r), expr.dataType)

    case Multiply(l, r, _) =>
      VecMultiply(translate(l), translate(r), expr.dataType)

    case Divide(l, r, _) =>
      VecDivide(translate(l), translate(r), expr.dataType)

    case UnaryMinus(child, _) =>
      VecNegate(translate(child), expr.dataType)

    // -- Comparisons --

    case EqualTo(l, r) =>
      VecEqualTo(translate(l), translate(r), l.dataType)

    case LessThan(l, r) =>
      VecLessThan(translate(l), translate(r), l.dataType)

    case LessThanOrEqual(l, r) =>
      VecLessThanOrEqual(translate(l), translate(r), l.dataType)

    case GreaterThan(l, r) =>
      VecGreaterThan(translate(l), translate(r), l.dataType)

    case GreaterThanOrEqual(l, r) =>
      VecGreaterThanOrEqual(translate(l), translate(r), l.dataType)

    // -- Boolean logic --

    case And(l, r) => VecAnd(translate(l), translate(r))
    case Or(l, r) => VecOr(translate(l), translate(r))
    case Not(child) => VecNot(translate(child))
    case IsNull(child) => VecIsNull(translate(child))
    case IsNotNull(child) => VecIsNotNull(translate(child))

    case unsupported =>
      throw new UnsupportedOperationException(
        s"VecColumnarRule.translate: unsupported expression " +
          s"${unsupported.getClass.getSimpleName}: $unsupported\n" +
          s"Check canVectorize before calling translate.")
  }
}
