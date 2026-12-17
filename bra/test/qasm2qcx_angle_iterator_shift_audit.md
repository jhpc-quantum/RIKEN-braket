# Angle iterator shift assignments: Stage 1 audit

This audit records the starting point for #844; it does not change converter
behavior. OpenQASM defines angle shifts on their bit representations by an
unsigned integer, discarding bits shifted off the end. See the [classical
instructions](https://openqasm.com/versions/3.1/language/classical.html#classical-bits-and-registers).

- Scalar `<<=` and `>>=` form the equivalent binary expression and assign its
  result. The result retains the left angle's width and sizedness; count width
  does not promote it. The converter also accepts nonnegative signed counts.
- Zero counts preserve the bits, counts at least the angle width yield zero,
  and reached negative signed counts fail. These boundary rules are documented
  converter choices. Runtime lowering captures the angle before the count,
  evaluates both once, and guards the native shift against oversized counts.
  Skipped executable paths do not execute domain checks.
- Whole angle array iterators and supported static and runtime slices use
  private storage and retain angle metadata. Their loop validation and
  assignment visitor reject `<<=` and `>>=`, even in skipped paths and empty
  enclosing loops. The scalar assignment expression helper already recognizes
  both operators.
- Extend both iterator checks and reuse expression validation and angle copy
  lowering. Selected-bit writes remain outside this issue. Test self-referential
  counts, widths and sizedness, zero and oversized counts, reached and skipped
  negative counts, operand errors, source independence, live reads, control
  flow, slices, shadowing, and gate use with and without fusion.
