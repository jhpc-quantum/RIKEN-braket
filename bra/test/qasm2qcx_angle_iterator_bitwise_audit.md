# Angle iterator bitwise assignments: Stage 1 audit

This audit records the starting point for #842; it does not change converter
behavior.

- Scalar angle `&=`, `|=`, and `^=` use the corresponding binary angle
  expression. Angle operands of different widths are widened by appending low
  zero bits, and the result is converted to the destination width. Non-angle
  operands are rejected. The existing scalar numerical tests exercise mixed
  widths, self-reference, and every supported width.
- Scalar lowering captures operands before updating the destination. The
  existing expression and copy helpers provide the same behavior needed for
  iterator assignments, including a wider right operand.
- Mutable angle array iterators use private storage and retain angle type and
  width metadata. Whole-array and supported static and runtime slice loops
  permit `=`, `+=`, `-=`, `*=`, and `/=`, but both loop validation and the
  assignment visitor currently reject the three bitwise assignments. The
  restriction applies even in skipped bodies and empty outer loops.
- Extend both checks and reuse the existing expression validation and angle
  copy path. Validate the complete expression rather than narrowing the right
  operand before the operation. Indexed iterator writes and shift assignments
  remain separate work.

Tests should cover widths and sizedness, self-reference, nested expressions,
skipped paths, operand evaluation and errors, source-array independence and
live reads, shadowing, loop control, slices, and gate use with fusion.
