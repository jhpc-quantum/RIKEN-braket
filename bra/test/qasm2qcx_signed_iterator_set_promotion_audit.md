# Signed iterator set-element promotions: Stage 1 audit

This audit supports #824. It records specification evidence and converter
behavior without changing validation or selecting a new conversion policy.

## Specification evidence

The OpenQASM [3.1 for-loop rules](https://openqasm.com/versions/3.1/language/classical.html#for-loops)
require each set value to be implicitly promotable to the iterator type. The
[casting rules](https://openqasm.com/versions/3.1/language/types.html#casting-specifics)
describe C99-like integer promotions and conversions and require implementations
to document certain precision-losing cast results. The passages reviewed do
not give a complete decision table for arbitrary OpenQASM integer widths,
unsized values, integer literals, and whether a particular narrowing assignment
qualifies as an implicit promotion. The 3.1 expression grammar and operator
rules must not be replaced with a rule based solely on operand values.

The converter's existing signed arithmetic policy computes checked native INT
intermediates for supported signed expressions. That is an implementation
policy, not proof of the OpenQASM source-level type of every expression or of
its implicit promotability to a narrower iterator.

## Current behavior

For an `int[8]` iterator, direct explicitly sized `int[16]` and `uint[8]`
or wider set elements are rejected even if their value fits. Direct `int[8]`
or narrower signed values and explicitly sized UINT values narrower than eight
bits are accepted; reached values are checked for representability. Untyped
integer literals and unsized INT values remain accepted subject to value
checks. An explicit `int[8](...)` cast establishes the target width and uses
its existing conversion policy.

Probes with `int[16] wide=1; int[8] small=1; uint[7] u=1;` show that
`wide+0`, `-wide`, `small+0`, and `u+uint[7](0)` are accepted for `int[8]`
sets. `wide` and `uint[8](u)` are rejected, while `int[8](wide+0)` is
accepted. These outcomes are the same when the set loop is nested inside an
empty outer loop; type validation does not inspect a runtime value there.
Value fit therefore cannot explain or resolve the difference between a direct
signed operand and its compound expression.

## Implementation paths and risks

`__validate_sized_signed_set_types` checks UINT result metadata and handles
direct signed identifiers, explicit casts, and direct array reads. For other
signed expressions it currently has no source-width result and falls back to
value representability. `__integer_operand_info` resolves `ValueType`, UINT
width, and runtime dependence; for signed results it does not return a signed
width. `__integer_result_type` applies the existing backend promotion policy,
while `__native_signed_operand` is an admissibility helper, not a general
source-language type inference function.

Any new type-only inference must validate names and operands without evaluating
values, preserve explicitly sized versus unsized types and captured widths,
and respect iterator shadowing and empty loops. Do not infer a cast result from
the cast's input width, or infer a binary result solely by taking its widest
leaf: operators and explicit casts can change result types. Keep runtime set
capture order and reached-value checks separate from static type validation.

## Decisions needed before implementation

Choose and document a policy for: (1) literal and unsized INT expressions;
(2) the source-level result of supported unary and binary signed operators;
(3) which result types can be implicitly promoted to `int[n]`; and (4) which
cases remain unsupported pending a complete specification interpretation.
Compare conservative rejection against existing accepted usage and the prior
documented value-based policy. Preserve explicit `int[n](...)` as the
intentional way for a user to request narrowing, where its existing cast rules
allow it. Tests should cover constant and runtime expressions, casts,
same/narrow/wide widths, signed/unsigned results, nested scopes, and errors in
skipped paths before applying the decision consistently.
