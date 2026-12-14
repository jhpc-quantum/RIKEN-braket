# Initial sized signed division and remainder policy

This policy defines the intended first implementation for #802. It extends
`qasm2qcx_signed_arithmetic_contract.md`; it does not claim the exact rules
below are mandated by OpenQASM. The evidence and current behavior are recorded
in `qasm2qcx_signed_division_remainder_audit.md`.

## Supported expressions

Extend the existing signed-only arithmetic subset from binary `+`, `-`, and
`*` to include `/` and `%`. Operands may be supported signed scalars,
integer literals, direct reads from one-dimensional sized signed arrays, and
nested expressions recursively composed from these operations. Preserve
existing index validation and bounds checks. UINT and other non-signed
operands, explicit casts as expression operands, and active loop iterators as
arithmetic operands remain outside this extension. Existing accepted forms
outside the subset retain their prior behavior.

The same expression subset is allowed on the RHS of supported signed scalar
and signed array-element `+=`, `-=`, and `*=` assignments. For example,
`a += b / c` is included; the operators `/=` and `%=` themselves remain outside
the new sized-signed compound-assignment support. Previously accepted native
width forms must not be unintentionally restricted.

## Arithmetic and conversion

Promote supported signed operands to native QCX INT intermediates, as in the
existing signed-only arithmetic policy. Divide with truncation toward zero;
define remainder as `a - trunc(a / b) * b` in mathematical integer arithmetic.
Thus `-7 / 3 = -2`, `-7 % 3 = -1`, `7 / -3 = -2`, and `7 % -3 = 1`.
This extends the current converter and bra behavior; the available OpenQASM
passages do not explicitly settle negative operand rounding or remainder sign.

Check each reached native operation. A zero divisor fails for both `/` and
`%`. Native `INT_MIN / -1` fails as an overflow; `INT_MIN % -1` returns zero
without computing the overflowing quotient. Constant evaluation and runtime
execution must agree on values and on whether an evaluated operation fails,
although their diagnostic mechanisms may differ. Constant-only contexts may
diagnose an invalid evaluated constant during conversion.

Convert to a sized scalar or supported array-element destination only after
the complete RHS succeeds. For supported compound assignment, capture the
target and its original value first, evaluate the complete RHS, perform the
checked compound operation, convert to the target width, then write. Any
reached divisor, overflow, or index error prevents the final target write.

## Evaluation and validation boundaries

Preserve the converter's established right-before-left ordinary binary
evaluation for this focused extension, including nested expressions; it is a
documented limitation relative to OpenQASM's stated left-to-right order, not a
claim of specification conformance. Runtime operations in skipped branches or
short-circuit operands must not execute. Static names and types are still
validated in skipped paths and empty loops, consistent with the existing
converter paths. Static index checking in empty expanded loops follows the
existing separately documented behavior and must not be assumed to execute.

## Examples for validation

- `int[8] a=-7; int[8] b=3; int q=a/b; int r=a%b;` yields `-2` and `-1`.
- `int[8] a=-128; int[8] b=-1; int q=a/b; int[8] n=a/b;` computes 128 in
  native INT; `q` is 128 and `n` is -128 after destination conversion.
- If `b` is zero, a reached `a/b` or `a%b` fails; a skipped runtime
  expression performs neither check.
- `int[8] a=10; int[8] b=-7; int[8] c=3; a+=b/c;` stores 8. If `c` is
  zero, the final write to `a` is not reached.
- With native-width `m=INT_MIN`, reached `m/-1` fails and `m%-1` yields 0.

Test all sign combinations, width 1, 8, and native width, constant and runtime
values, array reads with static and runtime indices, nested expressions,
ordinary and supported compound destinations, overflow, zero divisors,
skipped execution, and preservation of existing unsupported forms.
