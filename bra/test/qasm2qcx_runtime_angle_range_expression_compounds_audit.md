# Runtime expression compounds on angle ranges: Stage 1 audit

This audit records the starting point for #858; it does not change converter
behavior. OpenQASM angle-bit slicing produces bit arrays, and bitwise compound
operators require equally sized bit-register operands. See [classical value
bit slicing](https://openqasm.com/versions/3.1/language/types.html#classical-value-bit-slicing)
and [classical instructions](https://openqasm.com/versions/3.1/language/classical.html#classical-bits-and-registers).

- Plain runtime angle-range assignments already accept direct and nested runtime
  bit-register and angle-range expressions. The destination address, original
  angle and positions are captured before the RHS; RHS leaves have independent
  capacities and lengths, nested binary nodes check their reached lengths, and
  the completed RHS length is checked before a single angle update.
- Runtime angle-range bitwise compounds with fixed-width RHS expressions use a
  separate path. They capture the original selected bits, evaluate the RHS, and
  commit one private UINT result. The runtime expression path currently accepts
  only `=`, so both direct and nested runtime-range RHS compounds are rejected.
- Runtime bit-register range expression compounds already snapshot the selected
  destination bits before evaluating their RHS tree, then check the final length
  and combine snapshots. The angle version can reuse tree evaluation and the
  snapshot-combine machinery, while preserving angle destination address capture,
  iterator private storage, and the final single UINT commit.
- Preserve the existing plain and fixed-width paths and their check timing.
  Validate types and names even on skipped paths; bounds, duplicate checks,
  operand lengths and RHS domains execute only when reached. Check destination
  validity before RHS evaluation and preserve independent RHS leaf evaluation,
  overlapping reads, temporary cleanup, hoisted declarations and output limits.
