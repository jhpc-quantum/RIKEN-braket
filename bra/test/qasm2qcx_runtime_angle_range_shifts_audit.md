# Runtime angle range shifts: Stage 1 audit

This audit records the starting point for #852; it does not change converter
behavior. OpenQASM defines angle-bit slices as bit arrays and permits shifts
and their compound assignments by an unsigned integer. See [classical value
bit slicing](https://openqasm.com/versions/3.1/language/types.html#classical-value-bit-slicing)
and [classical instructions](https://openqasm.com/versions/3.1/language/classical.html#classical-bits-and-registers).

- Plain and bitwise compound runtime angle-range assignments capture the
  destination address and angle, normalize and check the range positions, and
  update a private UINT copy before a single destination commit. Their RHS is a
  fixed-width register and therefore provides a compile-time position capacity.
  Shift assignments have a scalar count and no fixed RHS width; the selected
  length must instead come from the captured runtime range.
- Runtime bit-register range shifts capture positions with capacity bounded by
  destination width and the configured limit, check for duplicates, snapshot
  selected bits, evaluate the distance once, and shift in selection order with
  private source/result arrays. They accept INT/UINT counts, check reached
  negative signed counts, and produce zero for counts at least the selected
  length. Checks and count evaluation are skipped on unexecuted paths.
- Runtime angle-range destination validation currently rejects `<<=` and
  `>>=`. Fixed angle selections and runtime bit-register range destinations
  already accept them. Reuse range capture, duplicate checking, distance
  validation, and bounded shift loops while extracting bits from and committing
  to a captured angle copy. Preserve iterator binding and array address capture,
  temporary ownership, output limits, and destination-before-count evaluation.
- Test positive, negative, and nonunit range steps, runtime lengths and range
  reentry, unsigned and signed count boundaries, self-referential counts,
  invalid and skipped domains, duplicate aliases, source-array independence,
  nested iterator shadowing, and gates with and without fusion.
