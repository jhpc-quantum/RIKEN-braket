# Runtime RHS expressions on static angle selections: Stage 1 audit

This audit records the starting point for #860; it does not change converter
behavior.

- Writable explicitly sized scalar angles, array elements, and mutable angle
  iterators already support static single-index, set, and range destinations
  with fixed-width bit-register RHS expressions. A single selected angle bit
  is a `bit[1]` register. Direct and nested runtime bit-register or angle-bit
  range RHS expressions are currently rejected for these destinations.
- Static bit-register selections already accept runtime RHS expression trees.
  Runtime angle-range destinations also accept such trees, capturing each source
  independently and checking binary operand lengths and the final destination
  length when reached. Direct range copies and fixed-width expressions retain
  their existing paths and timing.
- Static angle selection metadata carries the ordered indices and known width.
  The existing angle write path resolves the scalar, checked array-element, or
  mutable iterator destination and works on a private UINT snapshot. A runtime
  RHS path can reuse expression-tree evaluation and static bit updates after a
  reached equality check, with one final destination commit.
- Reject static duplicate or out-of-bounds destinations at conversion time.
  Validate names, source types, and syntax even in skipped paths, while runtime
  RHS bounds, arithmetic, and length checks execute only when reached. Preserve
  independently captured RHS accesses, overlap behavior, iterator copies,
  temporary cleanup, hoisted declarations, and resource limits.
- Runtime-valued destination indices and sets, and bitwise compounds with a
  runtime-range RHS, are outside #860. Unsized angle selection remains unsupported.
