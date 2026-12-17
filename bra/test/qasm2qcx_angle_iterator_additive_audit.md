# Additive angle iterator assignments: Stage 1 audit

This audit records the starting point for #838; it does not change converter
behavior.

## Language and converter rules

OpenQASM specifies angle addition and subtraction and their compound
assignments, using angle bit representations and width-dependent modular
arithmetic. See the [angle operations](https://openqasm.com/versions/3.1/language/classical.html#angles)
and [casting rules](https://openqasm.com/versions/3.1/language/types.html#casting-specifics).
The converter additionally supports its documented cross-width promotion rules.

- Scalar `angle` supports `+=` and `-=` with angle expressions, including
  self-reference and operands of different widths. Direct float and integer
  operands are rejected; explicit conversion to angle can be used.
- `__angle_assignment_expression` builds the corresponding binary expression.
  Angle arithmetic snapshots operands in evaluation order at the promoted width,
  computes the result modulo that width, and `__emit_angle_copy` converts the
  completed result back to the destination width.
- Narrowing the RHS first is incorrect. For example, zero in `angle[4]` minus
  bit pattern `00000001` in `angle[8]` produces `11111111` at width 8, then
  narrows to `1111` at width 4. Pre-narrowing the RHS would lose the borrow.
- Whole angle-array iterators and supported static/runtime slices already allow
  plain `=`. Their binding retains angle width and sizedness while the copied
  value lives in private UINT storage. They currently reject `+=` and `-=`,
  including inside skipped paths and nested loops.
- Iterator initialization may widen source elements, but never narrows them.
  This is separate from destination conversion after compound assignment.
  Reusing active iterator metadata is essential when it shadows an outer name.
- Multiplicative, division, bitwise, shift, selected-bit, and measurement
  writes remain outside #838.

## Validation priorities

Test both operators across whole-array and slice loops, matching and mixed
widths, sized and unsized iterators, modular wraparound and cross-width borrow,
`value += value` and RHS expressions referring to the original value. Verify
source independence, live future-element reads, nested control flow and
shadowing, `break` and `continue`, empty/skipped validation, failure cleanup,
and use of the updated iterator as a gate parameter, with and without fusion.
