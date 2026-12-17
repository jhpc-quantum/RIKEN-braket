# Runtime expressions into angle ranges: Stage 1 audit

This audit records the starting point for #856; it does not change converter
behavior. OpenQASM angle-bit slices are bit arrays, which support bitwise
operations, shifts, and rotations; binary bitwise operands must have matching
widths. See [classical value bit slicing](https://openqasm.com/versions/3.1/language/types.html#classical-value-bit-slicing)
and [classical instructions](https://openqasm.com/versions/3.1/language/classical.html#classical-bits-and-registers).

- Plain runtime angle-range assignment accepts fixed-width RHS expressions and
  direct runtime bit-register or angle-range copies. Nested RHS expressions
  containing runtime ranges are rejected. Compound assignment with such RHS
  expressions is also outside #856.
- Runtime bit-register range destinations already support nested expression
  trees with `~`, `&`, `|`, `^`, shifts, `rotl`, and `rotr`, combining runtime
  angle or bit-register ranges and supported fixed-width register leaves.
  Tree leaves capture their own ranges and capacities independently; binary
  nodes check operand lengths after both children are evaluated.
- Direct runtime range copies into angles capture the angle destination and
  positions, reject duplicate destinations, snapshot the independent RHS, then
  check final lengths and commit one private UINT update. The same emitter can
  consume the existing expression tree, but direct copies must retain their
  current recognition and check timing. Fixed-width expressions must also keep
  their existing path.
- Validate operator and leaf types and source visibility in skipped paths;
  runtime bounds, domains, per-node length checks, and final length checks run
  only when reached. Snapshot the complete RHS before modifying the destination,
  preserve iterator-copy semantics and array addresses, hoist temporary
  declarations out of generated loops, and retain storage/output limits and
  cleanup on success and failure.
