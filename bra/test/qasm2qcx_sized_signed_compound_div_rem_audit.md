# Sized signed compound division and remainder: Stage 1 audit

This assessment supports #804. It records current behavior and the intended
implementation path without changing converter behavior. It builds on the
converter policy in `qasm2qcx_signed_division_remainder_contract.md`.

## Current behavior

On a host with 32-bit native INT, `int[8] a=-7; a/=3;` and `a%=3` are
rejected as compound assignments to a sized signed scalar. The same operators
on an `int[8]` array element are rejected as compound assignments to a sized
signed array element. Probes in `if(false)` and an empty expanded loop are
also rejected. These are static converter checks.

For an explicitly sized native-width scalar, `/=` and `%=` already work:
the tested `/=` emits a native compound instruction, while `%=` uses a
temporary result before writing the target. Bra probes produced -2 and -1
for `-7 /= 3` and `-7 %= 3`. Native `INT_MIN %= -1` yielded zero;
`INT_MIN /= -1` failed with integer division overflow; and reached zero
divisors failed for both operators. Preserve this native scalar path and do
not infer that these probes cover every operand or index case.

## Implementation paths

Two loop-body validator guards and two normal-emission guards restrict sized
signed scalar and array-element compound operators to `+=`, `-=`, and `*=`.
The RHS is classified with `__is_initial_signed_arithmetic`, which already
supports signed-only `/` and `%` expressions and direct signed array reads.
Admitting `/=` and `%=` in the relevant guards can therefore reuse the same
RHS subset while preserving rejection of mixed UINT, casts, unsupported
operators, and iterator values as arithmetic operands.

`__emit_sized_signed_compound_assignment` already snapshots a captured scalar
or array element, evaluates the RHS, emits `LET snapshot <operator> rhs`,
converts the result to the target width, and writes the target last. The array
caller captures and checks the destination index before invoking the helper
and keeps the index temporary live until its `finally` block. Bra implements
checked native INT `/=` and `%=`; the remainder path handles divisor -1
without executing undefined C++ `INT_MIN % -1`. The helper appears reusable,
but the combined emitted sequence and temporary cleanup must be verified
after enabling the operators. The element-width conversion is performed only
after the checked operation succeeds.

Native-width scalar compounds currently take a separate generic path;
preserve it. Sized signed array elements, including native-width ones, use the
new helper path. A narrow target cannot itself hold native `INT_MIN` on a
wider host, but a native-width array element or an RHS intermediate can reach
native boundary cases. Test those cases explicitly rather than assuming all
target widths exercise them.

## Validation targets

- Cover all sign combinations, widths 1, 8 and native width, scalar and array
  targets, mixed signed widths, literal/constant/runtime and nested RHS values.
- Check self-reference and aliased reads, constant/runtime/negative indices,
  destination and RHS bounds errors, and destination index capture once.
- Verify zero divisors, native `INT_MIN / -1` and `INT_MIN % -1`, completed
  result narrowing, and that generated target writes follow all checks.
- Exercise skipped branches, short-circuit RHS expressions where supported,
  runtime and expanded loops, and empty-loop validation. Reached runtime
  operations should fail; skipped operations must not execute their checks.
- Confirm temporary cleanup after converter errors and keep unsupported mixed
  signed/unsigned forms, other compound operators, and existing native-width
  behavior unchanged. Execute representative QCX with bra.
