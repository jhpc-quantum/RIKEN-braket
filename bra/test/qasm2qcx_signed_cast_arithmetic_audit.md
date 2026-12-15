# Explicit signed casts in arithmetic: Stage 1 audit

This audit supports #814 and records current behavior; it does not change the
converter or assert that OpenQASM specifies the converter's overflow policy.

## Specification and existing policy

The OpenQASM [3.1 type and casting rules](https://openqasm.com/versions/3.1/language/types.html)
define explicit casts as expressions and say standard-type promotion and
conversion rules mimic C99. Casts of constant inputs produce constant values.
The [3.0 classical-instruction rules](https://openqasm.com/versions/3.0/language/classical.html)
describe expression evaluation order. These references do not establish a
complete overflow rule for every supported width and implementation.

The converter already documents its own policy: a sized signed conversion
produces the normalized two's-complement value before use; supported signed
arithmetic uses checked native INT intermediates and only converts to the
destination width after the complete expression. Division truncates toward
zero; zero-divisor and native overflow checks remain as documented. Admitting
cast operands must preserve this policy and existing left-to-right evaluation.

## Observed behavior

The converter currently rejects `int[8](128)+1`, `int[8](f)+1` for runtime
REAL `f`, `int[8](u)+1` for `uint[8] u`, and `int[8](bits)+1` for `bit[8]`
`bits`. It likewise rejects a cast of a direct sized signed array read, unary
negation of a sized cast, nested expressions, and `int[8]` compound assignment
with a cast RHS. A constant version and a version in `if(false)` are rejected
by static guards. These casts can already be used individually, subject to
their existing type, width, range, and array bounds restrictions.

## Relevant paths and constraints

`__is_initial_signed_arithmetic` is a structural, non-evaluating classifier
for the signed-only arithmetic subset. It recognizes literals, signed scalar
identifiers, unary and binary arithmetic, and optionally direct signed array
reads, but does not recognize `ast.Cast`. The global `visit` guard and
`__loop_expression_info` use it to reject unsupported expressions involving
narrow signed operands. Unary validation, signed scalar and array assignment,
and compound assignment have additional checks using the same classifier.

The classifier must not recursively require the cast *source* to be signed
arithmetic: existing `int[n]` casts support valid UINT, bit-register, REAL,
COMPLEX, Boolean, scalar-bit, and integer sources. Conversely, merely admitting
any cast structurally is insufficient: the existing cast analysis must still
validate its target width, source type, source order, and selection/index
bounds, including static validation in skipped paths. Avoid recursion between
the classifier and loop-expression validation.

Runtime casts may allocate temporaries and assert on invalid input or bounds.
Their result must remain live through its arithmetic consumer, be evaluated
once in source order, and be released afterward. Existing checked negation,
division, and remainder behavior must remain intact, including INT_MIN.
Iterator expressions and other unsigned operands outside an explicit signed
cast remain outside the existing signed-only subset. Array initializer lists
and other contexts have separate guards and must be tested before claiming
support.

## Proposed validation

Cover constant and runtime casts from each supported source category, nested
casts and arithmetic, unary negation, scalar and array assignments, compound
assignments, and direct indexed reads. Include width and type errors, invalid
REAL conversion, out-of-bounds indices, native overflow, zero divisors,
short-circuit/skipped branches, and empty loops. Compare runtime results and
failure order through bra and verify that temporary storage is cleaned up.
