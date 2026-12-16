# Mutable float array iterators: Stage 1 audit

This audit records the starting point for #830; it does not change converter
behavior.

## Language rules

The OpenQASM [for-loop rules](https://openqasm.com/versions/3.1/language/classical.html#for-loops)
allow assignment to a body-scoped iterator. Assigning it does not alter the
next iterable value or write back to an array element. Array slices can supply
the iterable. The [scoping rules](https://openqasm.com/versions/3.1/language/scope.html)
allow outer names to be shadowed and restored after the loop.

Floating-point arithmetic includes addition, subtraction, multiplication,
division, and power, with corresponding assignment operators. The converter's
current scalar subset is narrower, as described below.

## Current converter

- Whole float arrays and supported static and runtime slices read the current
  element into a reserved private `REAL` iterator on each reached visit. Reads
  are live: a body write to a future source element affects a later visit.
- Float array and iterator widths follow the existing native-REAL policy;
  declared `float[32]` and `float[64]` widths do not introduce rounding or
  precision conversion. Iteration does not support implicit cross-base types.
- `_RuntimeIteratorBinding` carries the FLOAT value type and storage name.
  Mutable-write analysis currently recognizes only INT and UINT iterators;
  loop validation rejects float iterator writes, including in skipped paths.
- Scalar float `=`, `+=`, `-=`, `*=`, and `/=` convert. Scalar `**=` and
  `%=` are rejected. Probes show plain assignment accepts INT, UINT, FLOAT,
  BOOL, and scalar BIT sources; direct COMPLEX assignment is rejected while
  an explicit float cast is accepted. These are existing converter behaviors,
  not a claim about every OpenQASM implicit-conversion rule.
- `__emit_classical_value_assignment` consults source-name type metadata before
  selecting the generic path. A float iterator can shadow an outer sized signed
  variable, so reusing this helper requires checking that outer metadata does
  not incorrectly control the iterator assignment.
- Float range and set iterators, measurement into a float iterator, and float
  power assignment remain outside this issue.

## Validation priorities

Verify whole-array and static/runtime-slice loops, source-copy and live-read
behavior, self-reference, nested control flow, `break` and `continue`, local
and iterator shadowing, native-REAL treatment, skipped/empty body validation,
unsupported operations, and temporary cleanup after failures. Compare accepted
assignment source types and errors with scalar-float behavior, then execute
representative cases through bra.
