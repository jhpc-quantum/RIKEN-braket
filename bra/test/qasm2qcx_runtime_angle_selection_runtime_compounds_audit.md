# Runtime RHS compounds on runtime angle selections: Stage 1 audit

This audit records the starting point for #866; it does not change converter
behavior. OpenQASM angle-bit slices produce bit arrays, and bitwise compound
operators require equal-sized bit-register operands. See [classical value bit
slicing](https://openqasm.com/versions/3.1/language/types.html#classical-value-bit-slicing)
and [classical instructions](https://openqasm.com/versions/3.1/language/classical.html#classical-bits-and-registers).

- Runtime single-index and set destinations on explicitly sized scalar angles,
  array elements, and mutable angle iterators accept fixed-width bitwise
  compounds and plain runtime-range RHS expressions. Direct and nested runtime
  range RHS expressions are rejected for `&=`, `|=`, and `^=`.
- The plain runtime RHS path captures the destination address and private UINT
  angle value, captures and validates each position, checks duplicate normalized
  positions for sets, evaluates the independently bounded RHS expression tree,
  checks its reached length, and commits once. The single-index selection has
  width one; set width is its number of entries.
- Static angle selections with runtime RHS compounds already snapshot original
  selected bits, evaluate the tree, check the reached length, and combine the
  snapshots before one commit. Runtime destinations can reuse that approach
  after capturing and checking their indices. Preserve source evaluation order,
  overlapping RHS reads, destination validation before RHS, iterator copies,
  cleanup and hoisted declarations.
- Keep existing plain and fixed-width RHS compound paths and their check timing.
  Validate names, types, and syntax on skipped paths; defer dynamic positions,
  duplicate checks, RHS domains, and length checks until reached. Test runtime
  bounds and duplicate aliases, self-references, mixed sources, nested loops,
  array-element addresses, source independence, and gates with fusion.
