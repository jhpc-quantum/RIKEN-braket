# Sized signed array write audit (#683)

This records the converter behavior before implementing sized signed array
values. The intended invariant is that every initialized element of a supported
one-dimensional `array[int[n], N]` contains its normalized signed `n`-bit value.
An uninitialized element is not evidence that a source program has assigned it;
this invariant does not define OpenQASM's uninitialized-value semantics.

## Current paths

| Path | Current behavior | Work needed |
| --- | --- | --- |
| Declaration and initializer list | Width is resolved in declaration scope and QCX uses INT storage. `__declare_array` emits ordinary INT assignment for each expression. `array[int[8], 2] a = {128, -129};` stores 128 and -129. | Normalize each supported initializer before storage. Preserve existing integer-source validation. |
| Direct element assignment | `visit_ClassicalAssignment` calls `__array_access`, then `__emit_classical_value_assignment`. Its sized-scalar branch checks `ast.IntType` rather than the array base type, so `a[i] = 255` stores 255. | Use the captured signed array type for ordinary element assignment; capture and bounds-check the index once and finish conversion before writing. |
| Element compound assignment | The generic integer emitters currently accept cases such as `a[0] += 127`, which can leave a value outside the element range. Other operations may be rejected by existing signed-expression checks. | Reject compound writes to sized signed array elements until their width-aware semantics are implemented, including validation in skipped paths. Do not assume native-width compounds are safe without auditing each operation. |
| Whole-array copy and copy initialization | Copy helpers require matching captured element signatures and lengths, then emit direct element copies. Different widths are rejected. | Direct copies preserve the invariant only once every accepted source write preserves it. Verify both initializer and assignment forms, including self-copy. |
| Static and runtime slice copies and initializers | Copy helpers check element signatures; slice emitters snapshot source values before destination writes where needed. Runtime paths capture positions and check bounds and lengths. | Preserve type/length checks, snapshotting, and overlap behavior; direct copies are safe only under the source invariant. Audit every route, including whole-to-slice and slice-to-whole forms. |
| Element reads and casts | Unsized INT reads and iteration can consume raw stored values. Sized scalar assignment and sized casts explicitly reject expressions mentioning narrow signed arrays. | Preserve existing restrictions until the write invariant is complete. Removing restrictions also requires checking width metadata, expression promotions, and skipped-path validation, not just storage normalization. |
| Iteration | Array loops load elements into an iterator; narrow signed iterators have separate restrictions. | Check that the iterator's type and conversion semantics are correct before expanding support. Do not bypass array element normalization. |

## Cross-cutting requirements

- Keep resolved element width and sizedness from declaration scope, including
  when a later loop iterator shadows a width constant. A specified native-width
  `int[W]` is still distinct from unsized `int` for type matching.
- Check all accepted element-writing operations, not only ordinary `=`. A
  compound operation, future bit-level mutation, or new copy path must not
  silently bypass the invariant.
- The existing `__emit_signed_scalar_conversion` handles INT and UINT inputs
  using private temporaries, including native INT minimum. Reuse it after source
  validation; do not turn implicit REAL or COMPLEX array assignments into
  supported conversions accidentally.
- Evaluate a runtime destination index once, perform its existing bounds check,
  and keep its temporary alive across source evaluation and conversion. Retain
  source snapshots and temporary cleanup on both success and failure.
- Static type and operator validation must also run for skipped branches and
  empty loops; runtime bounds and arithmetic checks must execute only on reached
  paths.
- Test initializer lists, constant and runtime writes, widths 1/8/native,
  negative and invalid indices, aliasing and overlapping slices, different
  widths, and forbidden writes. Validate generated QCX with bra.

## Specification and policy

OpenQASM arrays have a declared element type, and element assignment updates
the original array. Whole-array and slice assignments require matching types and
shapes. Out-of-range standard-type conversions are implementation-specific and
must be documented. The proposed modulo/two's-complement conversion is this
converter's existing policy, not a universal OpenQASM requirement. See
[OpenQASM 3.1 types and casting](https://openqasm.com/versions/3.1/language/types.html#arrays)
and [casting specifics](https://openqasm.com/versions/3.1/language/types.html#casting-specifics).
