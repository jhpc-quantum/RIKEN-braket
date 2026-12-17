# Selected-bit writes on angle iterators: Stage 1 audit

This audit records the starting point for #846; it does not change converter
behavior.

- Explicitly sized scalar angles and angle-array elements support selected-bit
  writes with `=`, `&=`, `|=`, `^=`, `<<=`, and `>>=`. Static single indices,
  sets and ranges, runtime single indices, and runtime sets are supported.
  Runtime-dependent range destinations are currently rejected even for scalar
  angles; their support is separate work. Unsized angle bit selection is also
  unsupported.
- Assignment and bitwise RHS values must be matching-width bit registers,
  including for a singleton selection. Shift RHS values must be scalar INT or
  UINT counts. Static duplicate destinations are rejected; runtime sets check
  normalized duplicates before evaluating the RHS. Bounds and runtime domains
  are checked when reached, while names and types are validated in skipped
  paths. See the converter guide's angle bit selection sections for details.
- Selection writes snapshot the original destination and capture positions
  and RHS values before one destination update. This preserves unselected bits
  and supports overlapping self-references without partial destination writes.
- Angle iterator reads already use their active binding and angle metadata.
  Three places currently prevent selected-bit writes: loop-body validation
  accepts only identifier iterator targets, destination selection rejects active
  iterators, and the scalar write emitter resolves identifier targets through
  the global name and expects ANGLE storage. Mutable iterator storage is UINT,
  so it needs explicit binding-aware resolution; shadowed non-angle or
  read-only iterators must remain protected.
- The implementation should reuse the scalar selection and update paths for
  supported selection forms and preserve the iterator's private copy, including
  nested shadowing and unsized restrictions. Tests should cover overlap,
  self-referential indices and RHS, dynamic duplicate/bounds failures, reached
  and skipped errors, cleanup, live array reads, break/continue, and gate use.
