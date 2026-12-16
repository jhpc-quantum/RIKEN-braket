# Mutable UINT array iterators: Stage 1 audit

This audit records the starting point for #828. It does not change converter
behavior.

## Language rules

The OpenQASM [for-loop rules](https://openqasm.com/versions/3.1/language/classical.html#for-loops)
allow assignment to the body-scoped iterator. Such an assignment does not
change the next value supplied by the iterable; an array iterator is not a
reference to its source element. The rules also allow iteration over array
slices and permit source element types that implicitly promote to the iterator
type. [Scoping rules](https://openqasm.com/versions/3.1/language/scope.html)
allow the iterator and inner declarations to shadow outer names.

## Current converter

- Whole UINT arrays and supported static and runtime slices already supply
  iterator values by copying the current source element on each reached visit.
  Source reads are live: body changes to future source elements can affect
  later visits. Iterator width must be at least the source element width.
- `_RuntimeIteratorBinding` retains UINT width and sizedness, and collection
  lowering reserves a width-tagged UINT temporary throughout the loop body.
  Reusing that temporary for writes would keep source elements independent.
- Loop validation rejects all UINT iterator assignments, including nested or
  skipped assignments. The mutable-write analysis and assignment branch added
  for INT iterators currently recognize only signed iterators.
- Scalar UINT assignments currently accept `=`, arithmetic compounds,
  `**=`, bitwise compounds, and shifts. Conversion tests alone do not prove
  every operator's numeric behavior at all widths.
- Assignment normalization obtains destination width from variable or temporary
  metadata. Power and shift helpers also inspect variable-name metadata; an
  iterator's temporary storage and its binding must be handled explicitly so
  sized iterators cannot accidentally acquire native-width behavior.
- UINT range and set iterators remain unsupported independently of this issue.

## Implementation and validation considerations

1. Analyze writes through nested blocks using lexical bindings; preserve
   shadowing and validate skipped paths without evaluating them.
2. Use the iterator's own width, including widened and unsized iterators, for
   assignment conversion, compound operations, and storage normalization.
3. Reuse the source-copy behavior without writing through to the array. Test
   self-reference, live future-element changes, reentry, and `break`/`continue`.
4. Check whole arrays and both slice paths, nested loops, empty loops, invalid
   operators and types, cleanup after failures, and native-width boundaries.
5. Add operators only when their scalar lowering and width handling have been
   verified for iterator temporaries; document any remaining exclusions.
