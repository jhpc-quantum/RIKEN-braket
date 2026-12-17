# Runtime angle range destinations: Stage 1 audit

This audit records the starting point for #848; it does not change converter
behavior.

- A sized scalar angle, angle-array element, or mutable angle iterator can be
  assigned through supported static ranges and runtime single indices and sets.
  A runtime-dependent range destination is rejected for all three. Unsized
  angle bit selection remains unsupported.
- Runtime angle ranges already have selection metadata and range-position
  capture for reads. A runtime bit-register range destination captures and
  normalizes positions, checks the reached selected count against the known RHS
  width, rejects duplicate normalized positions, snapshots the RHS, and writes
  the destination after validation. It uses a bounded position table and QCX
  output limits. These behaviors are converter policy and should be reused
  where applicable, including deferred checks in skipped paths.
- Angle selection writes instead update a captured UINT copy, committing once
  after all values succeed. Scalar names, checked array-element addresses, and
  mutable iterator bindings each have distinct resolution paths. A runtime
  angle range destination must preserve the target address and original value
  across index and RHS evaluation, without writing back to an iterator's source.
- Add a dedicated plain-assignment path with a statically known RHS width and
  runtime length check. Reuse range capture, duplicate checking, fixed-width
  register expression evaluation, and angle bit updates. Preserve temporary
  ownership and cleanup on failure and avoid emitting a native shift before a
  position check. Runtime range RHS expressions and compound destination
  assignments remain outside #848.
- Test positive and negative bounds and steps, normalization and duplicate
  aliases, wrong counts and bounds, self-references and overlaps, runtime array
  indices, iterator shadowing and copies, skipped errors, cleanup, output
  limits, and gate use with and without fusion.
