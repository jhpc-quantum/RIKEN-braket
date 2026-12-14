# Ordinary binary arithmetic evaluation order: Stage 2 design

This design supports #806 and follows the findings in
`qasm2qcx_expression_evaluation_order_audit.md`. It proposes a focused fix for
ordinary `+`, `-`, `*`, `/`, and `%` lowering. It does not change converter
behavior or claim that OpenQASM 3.1 explicitly specifies the same general
operand execution rule as 3.0.

## Current ownership

`__visit_binary_expression` currently visits the RHS, saves its value, type,
and kind, then visits the LHS. Runtime array reads with a captured index are
materialized into a `TEMPORARY` by `__condition_operand`, which releases the
index only after the read. Static array reads and scalar identifiers can be
returned as `LVALUE`s. Nested arithmetic results are also temporaries.

The temporary allocator excludes names in `__used_temporary_variables` and
`__reserved_variable_names`; a completed operand temporary remains reserved
until the binary helper releases it after emitting the result. The enclosing
`visit_BinaryExpression` records the temporary set and releases newly owned
temporaries if an exception escapes. Result conversion may allocate additional
temporaries, which must remain live until the operation reads them. Constant
folding ordinarily produces literals and must retain its existing diagnostic
and reached-versus-skipped behavior.

## Proposed lowering

1. Visit the LHS and save its value, type, and kind. Retain any owned result
   temporary while visiting the RHS; do not release or reuse it.
2. Visit the RHS and save its value, type, and kind. Keep both operands live
   through type resolution, conversion, checked operation, and result creation.
3. Continue to pass values to folding and QCX in semantic LHS/RHS order;
   subtraction, division, and remainder must not reverse their arguments.
4. Release operand and conversion temporaries after the operation has consumed
   them. On a conversion-time error in either operand, preserve enclosing
   temporaries and release every temporary acquired by this expression.

An `LVALUE` may defer its actual QCX read until the operation is emitted.
For currently supported pure arithmetic operands, scalar identifiers and
static array element references do not themselves emit runtime checks, but a
change in evaluation order must not assume all future operands are pure or
that deferred conversions cannot fail. Probe observable checks and value
snapshots, including indexed operands and type conversions; materialize the
left value when necessary to preserve its evaluated value and check order.
Do not introduce unnecessary copies without verifying width metadata and
temporary ownership.

For constant expressions, visit the LHS first so two failing constant
operands report the left failure. Retain the existing distinction between
compile-time constant diagnostics and checks emitted for runtime expressions,
including branches and logical short-circuiting. The latter can generate RHS
instructions while making them unreachable at runtime; tests must execute the
generated QCX, not infer execution solely from instruction presence.

## Scope and validation

`__visit_binary_expression` dispatches power, shifts, bitwise, Boolean and
specialized angle expressions before ordinary arithmetic. Do not change their
ordering implicitly. The audit also found scalar comparisons are right-first;
fixing comparison lowering and assessing specialized register and angle paths
requires separate work. Documentation must identify that remaining limitation
and distinguish the explicit OpenQASM 3.0 rule from 3.1's precedence and
associativity wording.

Regression tests should include competing left/right failures in both orders,
constant folding, successful subtraction/division/remainder, nested temporary
operands and runtime array reads, a failing RHS after a live LHS temporary,
mixed-type conversions, target aliasing, skipped branches, and logical
short-circuiting. Check reserved temporary cleanup after converter errors and
execute numerical programs with bra. Run the complete converter suite and
update any tests that intentionally asserted the former instruction order.
