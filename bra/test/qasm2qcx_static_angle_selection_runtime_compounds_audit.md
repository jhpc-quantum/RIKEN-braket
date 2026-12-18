# Runtime RHS compounds on static angle selections: Stage 1 audit

This audit records the starting point for #862; it does not change converter
behavior. OpenQASM angle-bit slices are bit arrays, and bitwise compound
operators require equally sized bit-register operands. See [classical value
bit slicing](https://openqasm.com/versions/3.1/language/types.html#classical-value-bit-slicing)
and [classical instructions](https://openqasm.com/versions/3.1/language/classical.html#classical-bits-and-registers).

- Static angle single-index, set, and range destinations already accept plain
  runtime-range RHS expressions and fixed-width `&=`, `|=`, and `^=` operands.
  Direct and nested runtime-range RHS expressions are rejected for compounds.
- The plain runtime RHS emitter captures the scalar angle, array element, or
  mutable iterator destination in private UINT storage, evaluates the complete
  independently bounded expression tree, checks its reached length against the
  static selection width, and updates the selected bits before one commit.
- Fixed-width angle-selection compounds capture the original selected bits
  before RHS evaluation. Runtime angle-range expression compounds similarly
  snapshot selected bits and combine them after checking reached lengths. The
  static runtime-RHS path can reuse snapshot/combination machinery, preserving
  static selection order and the private original angle.
- Keep plain and fixed-width paths and their check timing unchanged. Validate
  target and source types, names, and static indices in skipped paths; defer
  runtime source domains and length checks until reached. Preserve overlapping
  explicit RHS reads, source-independent leaf evaluation, iterator copies,
  resource limits, hoisted declarations, and temporary cleanup.
