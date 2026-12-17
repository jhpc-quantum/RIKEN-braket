# Angle iterator scaling assignments: Stage 1 audit

This audit records the starting point for #840; it does not change converter
behavior.

## Language and converter rules

OpenQASM specifies angle multiplication and division by unsigned integers and
their compound assignments. The factor has the same width as the angle, and
the operations use the angle's unsigned bit representation. See the
[angle operations](https://openqasm.com/versions/3.1/language/classical.html#angles).

- Scalar `angle *= uint` and `angle /= uint` accept matching effective widths,
  including sized/unsized operands that match at native width. Mismatched
  widths, signed factors, and `angle /= angle` are currently rejected.
- Multiplication wraps modulo `2^width`; division computes the unsigned integer
  quotient of the stored angle bits and factor. The factor is an ordinary
  integer and its bits are not shifted to align with the angle.
- Scalar compound assignment builds the corresponding binary expression. The
  scaling path captures both operands separately before computing in private
  storage; the destination is updated only after the complete result succeeds.
  This matters when the factor expression reads the destination angle.
- Reached executable divisions use bra's UINT division-by-zero check, including
  a literal zero divisor. Skipped runtime paths do not execute it. A constant
  expression with a zero divisor fails during conversion.
- Whole angle-array iterators and supported static/runtime slices already allow
  `=`, `+=`, and `-=`. Their binding retains angle width and sizedness while
  the copied value lives in private UINT storage. They currently reject `*=`
  and `/=`, including inside skipped paths and nested loops.
- The current iterator validation accepts only FLOAT or ANGLE RHS types before
  checking the operator. Supporting scaling requires validating the complete
  angle/UINT expression, including the factor's promoted type and width,
  without evaluating runtime domains in skipped paths.
- Angle `/=` angle, bitwise and shift compound assignments, selected-bit
  writes, and measurement targets remain outside #840.

## Validation priorities

Test whole arrays and both slice paths, matching and mismatched widths,
sized/unsized native-width combinations, modular multiplication and truncating
division, self-referential factors, runtime factor reads and evaluation order,
reached versus skipped zero divisors, nested control flow and shadowing,
`break`/`continue`, source independence and live reads, cleanup after failure,
and gate parameters with and without fusion.
