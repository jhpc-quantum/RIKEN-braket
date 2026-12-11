# QCX feasibility for the initial signed-arithmetic contract

This Stage 3 assessment supports issue #788 and the agreed initial
[signed-arithmetic contract](qasm2qcx_signed_arithmetic_contract.md). It does
not enable any new OpenQASM arithmetic in the converter.

## Existing backend support

QCX `INT` has checked `LET +=`, `-=`, and `*=` operations. In
`bra/src/state.cpp`, `checked_signed_arithmetic` checks native INT bounds
before carrying out the operation and throws `std::overflow_error` on failure.
The existing converter can emit these operations on INT temporaries. The
existing sized-scalar assignment path evaluates the source expression first,
then uses `__emit_signed_scalar_conversion` and finally writes the destination.
The conversion snapshots its input and reconstructs the target-width signed
value using UINT bits, including a special case for native `INT_MIN`.

Thus, the agreed scalar-only `+`, `-`, and `*` subset appears implementable
without a new bra instruction: evaluate signed operands into native INT
temporaries, apply checked operations to the intermediates, and apply the
existing conversion only at the final sized destination. Preserve independent
temporary lifetimes and perform no destination write until all reached RHS
operations and the destination conversion succeed.

Existing native division and remainder checks also support the agreed deferred
policy: reached zero divisors fail; native `INT_MIN / -1` fails; native
`INT_MIN % -1` is zero. These observations do not implement or resolve promotion
for division and remainder on sized operands.

## Checks performed

Using the separate non-MPI executable `/tmp/braket-773-bin/bra` built from the
current workspace during the page-qubit investigation:

- `bra/test/integer_arithmetic_numerical.py` passed 517 representable and
  skipped-path cases, plus its checked overflow cases.
- `bra/test/qasm2qcx_signed_scalar_numerical.py` passed existing sized-scalar
  initialization, assignment, conversion, and skipped-path checks.
- `bra/test/integer_division_numerical.py` passed its division checks.
- A direct QCX probe computed `127 + 127 = 254`, then narrowed the completed
  result to signed eight-bit `-2` using UINT operations. A reached
  `INT_MAX + 1` failed with the checked-arithmetic diagnostic, and the same
  instruction behind a jump was skipped successfully.

These checks validate existing backend pieces, not the future converter
implementation. The temporary executable is a local test artifact, not a
project dependency.

## Converter work still required

The converter currently rejects narrow signed scalar arithmetic before it can
use those backend operations. A future implementation must introduce a
width-aware, signed-only eligibility check and carry its native-intermediate
type through nested expressions and constant evaluation. It must avoid simply
removing the existing broad guard: that guard also protects mixed UINT,
bitwise, shift, power, and other expression paths outside the agreed subset.

Narrow signed array reads need separate handling. Some currently accepted
expressions involving such reads use native arithmetic; the assessment has not
established their promotion semantics. Keep them outside the initial subset
and audit the existing behavior separately rather than silently expanding it.
Implement and test compound assignments, division, remainder, comparisons,
shifts, wider types and mixed signed/unsigned promotions in later scopes.

The implementation tests should compare constant and runtime results, native
overflow and skipped paths, destination preservation, nested operations,
`int[1]`, mixed signed widths, explicit native-width types, and both
unsized and sized destinations. The contract remains scoped to the converter
host and a compatible QCX backend integer representation.
