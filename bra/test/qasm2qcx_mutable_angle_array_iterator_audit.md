# Mutable angle array iterators: Stage 1 audit

This audit records the starting point for #836; it does not change converter
behavior.

## Language rules

The OpenQASM [for-loop rules](https://openqasm.com/versions/3.1/language/classical.html#for-loops)
allow assignment to a body-scoped iterator. An assignment does not alter the
next iterable value or write back to an array element. Array slices can supply
the iterable. The [scoping rules](https://openqasm.com/versions/3.1/language/scope.html)
allow outer names to be shadowed and restored after the loop.

## Current converter

- Whole angle arrays and supported static and runtime slices copy each current
  element into reserved private UINT storage, while the iterator binding keeps
  its ANGLE type, effective width, and sizedness. Reads are live: writes to
  future source elements affect later visits.
- An iterator must be at least as wide as the source angle element. Widening
  shifts the copied bits left to preserve the represented angle; narrowing the
  iterable's element type is rejected. Unsized angles use native UINT width.
- Mutable-write analysis currently recognizes INT, UINT, FLOAT, COMPLEX, and
  BOOL iterators. Angle iterator assignment is rejected, including nested and
  skipped writes. Indexed iterator targets are also rejected.
- Scalar angle `=` accepts ANGLE and FLOAT expressions, including explicit
  angle casts and self-assignment. Direct INT, UINT, BOOL, COMPLEX, and whole
  bit-register sources are rejected by the current conversion path.
- `__emit_angle_copy` uses `__visit_angle_conversion` with destination angle
  metadata. Float values are converted from radians; angle values are resized
  by shifting their bit patterns. Unlike iterator initialization, scalar
  assignment can also convert a wider angle to a narrower destination.
- Iterator assignment must use the active binding's angle metadata rather than
  source-name metadata from an outer variable or constant with the same name.
  It must keep that angle typing even though its backing temporary is UINT.
- Compound assignments, selected-bit writes, measurement targets, and angle
  range and set iterators remain outside #836.

## Validation priorities

Verify sized and unsized iterator widths, source-to-iterator widening, scalar
assignment widening and narrowing, radians conversion, self-assignment,
whole arrays and both slice paths, source-copy and live-read behavior, nested
control flow and shadowing, skipped and empty-body validation, unsupported
writes, gate parameters, and temporary cleanup after failure. Compare scalar
and iterator behavior and execute representative cases through bra.
