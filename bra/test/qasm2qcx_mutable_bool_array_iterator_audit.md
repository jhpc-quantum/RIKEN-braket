# Mutable Boolean array iterators: Stage 1 audit

This audit records the starting point for #834; it does not change converter
behavior.

## Language rules

The OpenQASM [for-loop rules](https://openqasm.com/versions/3.1/language/classical.html#for-loops)
allow assignment to a body-scoped iterator. An assignment does not alter the
next iterable value or write back to an array element. Array slices can supply
the iterable. The [scoping rules](https://openqasm.com/versions/3.1/language/scope.html)
allow outer names to be shadowed and restored after the loop.

## Current converter

- Whole Boolean arrays and supported static and runtime slices read each
  current element into a reserved private `INT`-backed Boolean iterator.
  Source reads are live: writes to future elements affect later visits.
- `_RuntimeIteratorBinding` carries the BOOL type and storage name. Mutable
  write analysis currently handles signed and unsigned integer, float, and
  complex iterators, while Boolean iterator writes are rejected, including in
  skipped paths. A Boolean iterator must retain BOOL type even though QCX uses
  integer storage, so conditions and logical operations keep Boolean semantics.
- Scalar Boolean assignment accepts BOOL and scalar BIT values, and literal
  INT or UINT values 0 and 1, including evaluated constant expressions.
  Other numeric values and runtime INT/UINT sources require an explicit
  `bool(...)` cast. These are observations about the converter subset, not a
  statement about every OpenQASM implicit conversion.
- Scalar Boolean compound assignments are rejected. Short-circuit expressions
  skip unreached arithmetic but still validate names and types.
- Scalar assignment lowering consults source-name metadata before selecting its
  generic path. A Boolean iterator may shadow an outer sized signed variable;
  assignment must use the active Boolean binding rather than outer metadata.
- Boolean range and set iterators and measurement into an iterator remain
  outside this issue.

## Validation priorities

Verify whole-array and static/runtime-slice loops, canonical values, source-copy
and live-read behavior, `flag = !flag`, scalar bit and explicit cast sources,
constant 0/1 versus other numeric sources, short-circuit behavior, nested loops
and shadowing, `break` and `continue`, skipped/empty validation, unsupported
operators, and cleanup after failure. Compare scalar and iterator behavior and
execute representative cases through bra.
