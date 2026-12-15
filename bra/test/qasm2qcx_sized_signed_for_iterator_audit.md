# Sized signed for iterators: Stage 1 audit

This audit supports #822 and records existing behavior without changing it.

## Specification evidence

The OpenQASM [3.1 for-loop rules](https://openqasm.com/versions/3.1/language/classical.html#for-loops)
describe assigning each iterable value to a typed, body-scoped loop variable.
Range elements derive their type from promotion of the start and stop, and
range endpoints are inclusive. Set and array elements must be implicitly
promotable to the loop-variable type. The loop variable's value does not
control the next iterable value if assigned in the body.

The [3.1 type rules](https://openqasm.com/versions/3.1/language/types.html#casting-specifics)
describe C99-like conversions and implementation-specific outcomes for
certain precision-losing casts. These passages do not by themselves establish
that every narrowing range, set, or array element is an allowed implicit
conversion or that it must wrap. The converter's documented two's-complement
normalization of sized signed assignments is an implementation policy; do
not automatically extend it to iterator values without a distinct decision
about the relevant iterable's typing and conversion legality.

The specification permits assigning to the loop variable within the body;
the converter currently rejects such assignments. Preserving that read-only
restriction is a documented subset, not a full implementation of this rule.

## Current behavior

`__validate_loop_header` validates the signed width and then rejects explicitly
sized signed iterators narrower than the host native INT width. Probes confirm
that constant range, constant set, runtime range, and signed-array loops with
`int[8]` iterators are rejected. A native-width explicitly sized signed
iterator is accepted. Assignment to an unsized loop iterator is rejected.

Compile-time expanded loops bind raw Python integers through
`__iterator_binding`; these bindings do not preserve signed-width metadata.
`_RuntimeIteratorBinding` carries a type and optional UINT or ANGLE metadata,
but currently has no signed type. Runtime set loops capture elements before
running any body and copy each captured value into iterator storage. Runtime
range loops capture their bounds and step, then use the same native INT storage
for progression and the body-visible iterator. Collection loops have separate
capture and element-conversion paths. These paths should be audited separately
before claiming support beyond ranges or sets.

Iterator recognition also affects expression typing, compile-time dependency
checks, name shadowing, constant and runtime loop validation, and restrictions
on iterator-dependent widths. Merely removing the header guard would treat
narrow values as native INT and would not apply an iterator conversion.

## Design decision for implementation

Keep the raw range progression distinct from the body-visible value. If a
future supported conversion narrows 128 to -128 for `int[8]`, a range
`[127:129]` must still progress and terminate using 127, 128, 129, rather
than incrementing the narrowed value. The same separation is relevant to
`continue`, captured set values, and source array iteration.

Before enabling out-of-range values, determine which implicit conversions the
specification permits for each iterable and explicitly choose and document
either a compatible conversion policy or rejection. A conservative first
subset can restrict itself to cases proven representable; it must not silently
truncate unsupported values. Runtime bounds cannot be declared representable
without checks. Test any chosen policy separately for constant and runtime
sources, and ensure no progression overflow or nontermination.

Compile-time iterator values need type/width metadata in addition to their
value; runtime iterators need a separate body-visible binding where conversion
is required. Preserve captured declaration widths across shadowing, existing
source evaluation order, loop-control transfers, and cleanup on failure.

## Validation priorities

Test widths one/eight/native, representable endpoints, out-of-range values,
positive/negative steps, zero-step errors, empty loops, nested scopes,
shadowing, `break` and `continue`, and runtime source capture. Check the
chosen policy independently for constant and runtime range/set/array forms;
defer unsupported iterable forms explicitly. Test conversion and arithmetic
uses of the iterator, invalid widths, and native INT progression boundaries.

## Stage 4: collection and conversion assessment

The specification expressly requires set and array element types to be
implicitly promotable to the loop-variable type. Its cited C99-like promotion
language does not provide a complete, unambiguous decision table here for
OpenQASM arbitrary widths and literal/set expressions. Representability of a
particular value alone does not establish that its type is promotable.

The initial array subset accepts signed array elements whose captured width is
no greater than the sized signed iterator width. This includes equal-width
values and lossless signed widening, for whole arrays and supported slices;
narrowing arrays are rejected even when their current values happen to fit.
Set validation also rejects explicitly sized signed scalar, cast, and direct
array-element sources wider than a narrow signed iterator, and requires UINT
sources to be explicitly sized and strictly narrower. Literals, unsized signed
values, and more complex signed expressions retain value-based checks. This is
not a complete type-based implicit-promotion table; treat the remaining cases
as a limitation rather than claiming full classification. Iterator mutation
remains unsupported.
