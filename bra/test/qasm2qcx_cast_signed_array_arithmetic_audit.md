# Casts of signed-array arithmetic: Stage 1 audit

This audit supports #818 and records existing behavior without changing it.

## Specification and converter policy

The OpenQASM [3.1 casting rules](https://openqasm.com/versions/3.1/language/types.html#casting-specifics)
describe casts and say that the result of a precision-losing cast outside the
target range is implementation-specific and must be documented. The converter
already documents checked native INT arithmetic and two's-complement width
conversion. Under that policy the inner expression must finish successfully
before the cast converts its result, and a destination conversion follows.
This policy should not be presented as a general OpenQASM overflow guarantee.

## Current behavior

With `array[int[8],2] a={127,-1}; int i=0; int[8] x=0;`, direct
`int[8](a[i])` is accepted. A cast around `a[i]+1` is rejected in scalar and
array element assignment, array initialization, outer arithmetic, nested
casts, a skipped `if`, and an empty expanded loop. The exact diagnostic
depends on which validation path runs first. Casts around mixed UINT operands
or unsupported power expressions are also rejected; those forms must not be
admitted merely because the outer cast is signed.

## Relevant paths

`__loop_cast_info` and `visit_Cast` separately reject sized INT casts when
their argument mentions a narrow signed array but is not a direct supported
read. Scalar and array assignment validation, and
`__emit_sized_signed_scalar_assignment`, use
`__sized_signed_array_read_assignment_supported` to admit a direct read or a
single cast of one. The assignment helper separately admits supported unary
and binary arithmetic. Array initializer elements use that same helper.
These checks must agree for top-level casts and nested expressions, including
static validation of skipped paths.

`__is_initial_signed_arithmetic` recognizes supported signed arithmetic and
direct sized signed array reads. Since #814 it classifies any explicitly sized
INT cast by its result type; it intentionally does not validate that cast's
argument. Therefore applying that classifier alone to a nested cast is not
sufficient to establish validity. Continue to validate each cast's width and
source through the normal cast and expression paths without evaluating it in
type-only analysis or creating recursive validation loops.

Evaluation must preserve captured declaration widths and array index checks,
left-to-right operand and initializer order, checked native overflow and zero
divisors, cast narrowing before subsequent operations, and temporary lifetimes.
An invalid runtime index or cast must fail only when reached, while invalid
static types and widths remain errors in skipped paths.

## Proposed tests

Cover scalar and array element assignment, initializer lists, nested signed
casts and outer arithmetic, direct and runtime indices, different cast and
destination widths, and casts around unary and binary arithmetic. Reject
mixed unsigned operands and unsupported operators at every nesting level.
Use numerical bra checks for cast-before-outer-arithmetic, narrowing, array
bounds, overflow, division by zero, first-failure order, and skipped paths;
check cleanup of temporaries on success and failure.
