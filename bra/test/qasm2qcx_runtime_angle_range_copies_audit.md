# Runtime range copies into angle ranges: Stage 1 audit

This audit records the starting point for #854; it does not change converter
behavior.

- Runtime angle-range destinations currently accept fixed-width bit-register
  RHS expressions. Direct runtime bit-register and angle-bit range sources are
  rejected for scalar angle, array-element, and mutable iterator destinations.
  Runtime-dependent source range expressions and compound operations remain
  outside this issue.
- Runtime bit-register range-to-range copies already capture and check the
  destination first, reject duplicate normalized destination positions, then
  capture the source range and compare reached counts. Source positions may
  repeat; a snapshot preserves overlapping copies. The direct-copy path uses
  bounded capacity, checks output limits, hoists temporary declarations, and
  preserves caller-owned temporaries.
- Runtime angle-range expressions can already be sources for bit-register
  destinations. Their source can be a sized scalar angle, constant, array
  element, or supported angle iterator. Angle sources require captured UINT
  storage and extraction in selection order; runtime bit-register sources use
  bit storage or the constant-register lookup path.
- Angle destinations capture an address and private UINT value before their
  range. The new direct-copy path must retain that address through source
  evaluation, check equal reached counts, snapshot all source bits, then update
  the private value and commit once. Destination duplicates remain errors;
  repeated source positions remain valid. Explicit RHS accesses retain their
  own bounds and runtime checks. Iterator updates must not write the source
  array element.
- Preserve source visibility, skipped-path validation without runtime domain
  evaluation, size and output limits, cleanup on failure, and temporary
  declaration hoisting. Check the exact existing direct-copy error timing when
  one range exceeds bounded capacity; do not assume nested-expression timing.
