# Sized signed integer exponentiation: Stage 1 audit

This audit supports #820 and records the current converter behavior without
changing it.

## Specification and existing policy

The OpenQASM [3.1 integer instructions](https://openqasm.com/versions/3.1/language/classical.html#integers)
include `**` and `**=`. Its operator table makes exponentiation right
associative. The specification's [casting and promotion rules](https://openqasm.com/versions/3.1/language/types.html#casting-specifics)
refer to C99-like integer promotions; the passages examined do not provide a
complete integer-power overflow and negative-exponent policy. Do not present
the converter's implementation choices as a general OpenQASM guarantee.

The existing native signed implementation accepts nonnegative exponents,
checks the native INT result, and rejects a negative exponent. Its constant
folding uses checked exponentiation by squaring, and runtime lowering uses
checked QCX operations and assertions. A skipped runtime path does not execute
its checks. Existing mixed signed/unsigned promotion and UINT modular-power
behavior are separate and must not be changed inadvertently. For sized signed
operands, a consistent initial policy is to compute a checked native INT power
and convert to a destination's width only after the result is complete.

## Current behavior

`int[8] a=2; int r=a**3;` and `int[8] e=3; int r=2**e;` are rejected,
as are direct sized signed-array reads, sized signed scalar and array-element
`**=`, sized constant expressions, and a skipped branch containing a narrow
power. Native signed `int a=2; int r=a**3;` is accepted. Narrow
signed/unsigned mixed powers are rejected and should stay outside the first
signed-only subset until promotion semantics are separately established.

## Relevant paths

The global visitor, `__loop_expression_info`, and skipped-body validation
guard narrow signed expressions using `__is_initial_signed_arithmetic`, whose
operator list excludes `**`. `__validate_power_types` separately rejects each
non-native signed operand; `__power_expression_info` also determines result
promotion and validates indices. Supporting nested powers requires these paths
to agree without broadening unsupported mixed types or bypassing cast checks.

`__fold_power` checks negative exponents and native signed overflow during
constant evaluation. `__visit_power_binary` evaluates operands in source
order and uses constant folding or runtime power emission. Preserve temporary
lifetimes, runtime checks, and the distinction between constant errors and
skippable runtime failures.

Sized signed scalar and array compound assignment validation currently permits
only `+=`, `-=`, `*=`, `/=`, and `%=`. `__emit_power_assignment` already
captures an indexed destination upstream and snapshots its value before the
RHS, but its existing final assignment path must be checked and adapted for
sized signed destination normalization. Avoid evaluating the destination index
or exponent more than once and write only after successful computation.

## Validation priorities

Test constant and runtime bases and exponents, widths one/eight/native,
negative bases, zero and negative exponents, native boundaries, signed
overflow, nested right-associative powers, and cast-before-power behavior.
Cover scalar and array destinations, source and destination indices,
self-references, source-order failures, skipped paths, and temporary cleanup.
Keep explicit negative tests for mixed unsigned operands, invalid index types,
and unsupported constructs.
