# Mutable complex array iterators: Stage 1 audit

This audit records the starting point for #832; it does not change converter
behavior.

## Language rules

The OpenQASM [for-loop rules](https://openqasm.com/versions/3.1/language/classical.html#for-loops)
allow assignment to a body-scoped iterator. An assignment does not alter the
next iterable value or write back to an array element. Array slices can supply
the iterable. The [scoping rules](https://openqasm.com/versions/3.1/language/scope.html)
allow outer names to be shadowed and restored after the loop.

The specification includes complex addition, subtraction, multiplication,
division, power, and corresponding compound assignments. The converter's current
scalar subset is narrower, as described below.

## Current converter

- Whole complex arrays and supported static and runtime slices read each
  current element into a reserved private `COMPLEX` iterator. Reads are live:
  a body write to a future source element affects a later visit.
- Complex array and iterator component widths follow the existing native
  complex-storage policy and do not introduce width-dependent rounding.
  Iteration does not support implicit cross-base types.
- `_RuntimeIteratorBinding` carries the COMPLEX value type and storage name.
  Mutable-write analysis currently recognizes INT, UINT, and FLOAT iterators;
  loop validation rejects complex iterator writes, including in skipped paths.
- Scalar complex `=`, `+=`, `-=`, `*=`, and `/=` convert. Scalar `**=` and
  `%=` are rejected. Plain scalar assignment probes accept INT, UINT, FLOAT,
  BOOL, BIT, and COMPLEX values, including a runtime scalar bit. These are
  observations about converter behavior, not a claim about every OpenQASM
  implicit conversion.
- Complex literal lowering may materialize both components in a temporary,
  preserving values such as signed zeros and small components. Iterator writes
  must retain that conversion path and release temporaries on failures.
- Scalar assignment lowering consults metadata by source name. A complex
  iterator may shadow an outer sized signed variable, so its assignment must
  use the active iterator binding rather than the outer declaration's type.
- Complex range and set iterators, measurement into a complex iterator, and
  complex power assignment remain outside this issue.

## Validation priorities

Verify whole-array and static/runtime-slice loops, both components of results,
source-copy and live-read behavior, self-reference, mixed numeric sources,
nested control flow, `break` and `continue`, local and iterator shadowing,
skipped/empty body validation, unsupported operations, and cleanup after
failures. Compare accepted assignment types and errors with scalar behavior,
then execute representative programs through bra.
