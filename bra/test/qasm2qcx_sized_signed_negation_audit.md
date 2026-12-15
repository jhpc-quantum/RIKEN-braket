# Sized signed unary negation: Stage 1 audit

This assessment supports #810. It records specification evidence and current
behavior; it does not change the converter. The intended policy must be
decided separately before implementation.

## Specification evidence

The OpenQASM [3.0 integer type description](https://openqasm.com/versions/3.0/language/types.html#integers)
defines sized signed and unsigned integers, and the [3.1 expression grammar](https://openqasm.com/versions/3.1/grammar/index.html)
includes unary minus. The [3.1 casting rules](https://openqasm.com/versions/3.1/language/types.html#casting-specifics)
say standard-type promotions and conversions mimic C99, but the passages
examined do not provide a complete unary-promotion and overflow table for
every OpenQASM integer width and target architecture. They should not be
treated as proving that arbitrary-width signed negation wraps. The separately
specified modulo negation for `angle` is not a signed-integer rule.

## Current behavior

On the 32-bit native INT test host, `int[8] a=-7; int r=-a;` is rejected.
The same is true for a sized signed constant, a runtime-indexed sized signed
array read, a nested `1+-a`, and `-(a+1)`. Probes inside `if(false)` and an
empty expanded loop also reject narrow negation. Different guards can report
the nested binary case before the unary-specific guard.

Native signed negation is already implemented. The accepted runtime form
`int a=INT_MIN; int r=-a;` snapshots the operand, asserts it is not INT_MIN,
and multiplies the temporary by -1. Bra probes confirmed a reached assertion
failure, successful skipped execution, and `-(-7)=7`. An evaluated constant
negation of a named INT_MIN is rejected with `InvalidNegationException`.
The spelling of the native minimum integer literal itself remains accepted:
the parser represents its sign as unary minus, and the implementation has a
specific exception for this literal. Do not confuse it with negating an
existing INT_MIN value.

## Relevant implementation paths

`visit_UnaryExpression` evaluates its operand, then rejects INT operands for
which `__native_signed_operand` reports non-native width. Accepted signed INT
operands use `__visit_native_int_negation`, which handles constants, checked
runtime multiplication, and temporary cleanup. `__negation_expression_info`
has a separate non-native guard used in type/dependency and loop validation;
both paths need consistent changes.

`__is_initial_signed_arithmetic` currently admits unary minus only when it is
applied directly to an integer literal. Supporting `-a`, `-v[i]`, and nested
negation in arithmetic and compound RHS expressions therefore requires a
structural extension to the classifier as well as the unary guards. Preserve
the INT_MIN literal exception and avoid silently admitting unsigned, Boolean,
bit, cast, or iterator operands into the signed-only expression subset.
Existing independent unsigned and angle negation behavior is outside this
task and must not be changed accidentally.

Sized scalar and array destinations already convert completed expressions to
their declared width. Direct array reads have separate captured-width and
bounds-checking paths. Any extension must keep the captured index and
intermediate value live, run checks only on reached runtime paths, and retain
the existing static validation policy for skipped branches and empty loops.

## Policy questions for Stage 2

- Whether to treat each supported sized signed operand as a native INT before
  negation, consistent with the existing signed binary arithmetic policy.
- Whether native INT_MIN negation should retain the current constant error and
  reached-runtime assertion, with destination narrowing only after successful
  negation. For example, this would make `-int[8](-128)` produce native 128
  before an `int[8]` destination converts it to -128.
- Which nested operands to admit initially, including direct sized signed array
  reads and recursively supported signed-only expressions. Keep existing
  runtime array bounds checks, evaluation order, skipped-path behavior, and
  literal handling explicit in the resulting contract.
