# Runtime RHS on runtime angle selections: Stage 1 audit

This audit records the starting point for #864; it does not change converter
behavior.

- Runtime single-index and index-set destinations on explicitly sized angles,
  angle-array elements, and mutable angle iterators already accept matching
  fixed-width bit-register RHS expressions. A single angle bit is a `bit[1]`
  selection; a set has a known width equal to its number of entries. Direct and
  nested runtime-range RHS expressions are currently rejected.
- Runtime destination indices are captured and bounds checked once in selection
  order; sets reject duplicate normalized destinations before RHS evaluation.
  Existing updates work on a private UINT angle copy and commit once, preserving
  overlap and unselected bits. The array-element address and iterator binding
  must remain reserved through source evaluation.
- Static angle destinations already accept independently captured runtime RHS
  expression trees and validate the final reached length against the static
  width. Runtime angle-range destinations have a separate dynamic-width path.
  A runtime single-index/set path can reuse the static expression evaluator and
  the existing runtime index capture and angle-bit update helpers.
- Preserve name/type and selector validation on skipped paths, but defer
  runtime bounds, duplicate, RHS domain and length checks until reached. Keep
  fixed-width RHS and compound paths unchanged. Snapshot the complete RHS
  before updating the private angle, preserve source evaluation and iterator
  shadowing, hoist temporary declarations, and retain cleanup and output limits.
- Bitwise compound assignments with runtime-range RHS expressions and runtime
  range destinations are outside #864.
