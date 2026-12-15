# Signed-array initializer arithmetic: Stage 1 audit

This audit supports #816 and records current behavior without changing it.

## Specification and converter policy

The OpenQASM [3.1 array rules](https://openqasm.com/versions/3.1/language/types.html#arrays)
describe initializer lists, global array declarations, and negative indexing.
The [3.1 grammar](https://openqasm.com/versions/3.1/grammar/index.html) permits
expressions in array literals. The [3.0 classical rules](https://openqasm.com/versions/3.0/language/classical.html#evaluation-order)
state that expressions are evaluated left to right; 3.1 describes operator
precedence and associativity. These references do not by themselves establish
every cross-element failure-order or signed-overflow rule. The converter's
existing documented policy evaluates initializer elements in source order and
uses checked native INT intermediates followed by destination-width conversion.

## Current behavior

For a sized signed source array, `{a[0], int[8](a[1])}` is accepted as a
sized signed-array initializer. `{a[0]+1}` and `{int[8](a[0])+1}` are
rejected, including when the index is a runtime variable. The corresponding
scalar initializer is accepted. Mixing a direct signed-array read and an
unsigned operand remains rejected. The parser rejects arrays declared inside
an `if` block, including a skipped block; this feature should not introduce
local array declarations.

`array[int[8],2] a={1,a[0]};` is currently accepted. The converter declares
the array before emitting its element initializers and writes elements in
source order. Preserve established behavior for reading an already-written
element; do not infer that reads of an uninitialized element have a defined
value. Whether other self-reference cases need a separate policy is outside
the scope of this audit.

## Implementation paths

`__declare_array` validates array shape and initializer
length, allocates storage, and visits literal elements sequentially. For each
sized signed element it calls `__loop_expression_info` for type checking,
then `__emit_sized_signed_scalar_assignment` with direct array reads enabled.
The helper already has a separate `allow_array_arithmetic` option used by
supported scalar and array element assignments. When enabled it applies
`__is_initial_signed_arithmetic` with direct array reads allowed. Existing
arithmetic lowering and destination conversion should be reused, but must be
tested for array-initializer contexts rather than assumed equivalent.

Existing source visibility checks, static and dynamic index bounds, temporary
ownership, source-order execution, and checked arithmetic must be preserved.
An expression with a supported explicit sized signed cast should be evaluated
through its existing cast path; direct unsigned operands, unsupported array
read forms, and non-arithmetic operators must not become accepted accidentally.
Do not change copy or slice initializer paths.

## Proposed validation

Test source and destination widths including one and native width, static and
runtime indices, nested expressions and casts, negative indices, and sequential
self-reference to already-written elements. Check native overflow, zero
divisors, invalid operand types, invalid static and reached runtime bounds,
first-failure order between initializer elements, and temporary cleanup.
Because OpenQASM arrays are global, skipped control-flow tests should target
expressions and existing validation paths rather than claim local array
declarations are valid.
