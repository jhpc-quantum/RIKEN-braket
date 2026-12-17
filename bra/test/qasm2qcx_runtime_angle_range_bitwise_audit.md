# Runtime angle range bitwise compounds: Stage 1 audit

This audit records the starting point for #850; it does not change converter
behavior. OpenQASM defines angle bit slicing as a bit-array selection and
supports equal-width bitwise compound assignments. See the [type rules](https://openqasm.com/versions/3.1/language/types.html#classical-value-bit-slicing)
and [classical instructions](https://openqasm.com/versions/3.1/language/classical.html#classical-bits-and-registers).

- Plain runtime angle-range assignment captures the destination address and
  angle value, then captures and checks positions, checks their count against
  the fixed RHS width, and rejects normalized duplicates before evaluating the
  RHS. It updates the private UINT copy and commits it once. The same path
  handles scalar angles, array elements, and mutable angle iterators.
- Fixed-width angle selections support `&=`, `|=`, and `^=` by capturing the
  original selected bits and binding a synthetic LHS read while evaluating the
  bit-register operation. Explicit RHS selections still perform their own
  reads and checks. Bit-register runtime-range compounds use the same operation
  helper with captured positions.
- Runtime angle-range destination metadata currently accepts only `=`. Its
  validation rejects the three compounds, including in skipped bodies and empty
  loops. Shift compounds and runtime-dependent range RHS expressions remain
  outside this issue.
- Extend destination metadata with the operator and extract the selected old
  bits from the captured angle using the already checked positions. Apply the
  existing bit-register operation helper to the snapshot and complete RHS;
  commit only after all checks and calculations succeed. Preserve cleanup,
  output limits, iterator storage, and destination-before-RHS evaluation.

Tests should cover selection order, widths, overlap and self-reference, bounds
and duplicate checks before RHS evaluation, reached and skipped RHS errors,
array addresses, iterator copies and shadowing, temporary cleanup, control
flow, and gate parameters with and without fusion.
