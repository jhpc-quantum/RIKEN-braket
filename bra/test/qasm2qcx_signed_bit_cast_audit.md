# Signed integer and bit-register casts: Stage 1 audit

This assessment supports #812; it does not change converter behavior.

## Semantics

The OpenQASM [casting rules](https://openqasm.com/versions/3.1/language/types.html#casting-from-bit)
require equal widths for conversions between `bit[n]` and `int[n]` and use
little-endian two's-complement representation. Thus `bit[8]` pattern
`"11111111"` represents `int[8]` value -1; `"10000000"` represents -128.
Width mismatches require explicit slicing, even when a value would fit.
Scalar `bit` is distinct from `bit[1]` and must retain its existing rules.

## Existing behavior and implementation

On the current converter, direct casts `int[8](bits)` and `bit[8](signed)`
are rejected, including a direct constant-register-to-signed cast. The
explicit compositions `int[8](uint[8](bits))` and
`bit[8](uint[8](signed))` convert successfully. Successful conversion alone
does not establish numerical correctness; existing signed/UINT and UINT/bit
numerical tests exercise the individual paths.

`__uint_bit_cast_info` determines register expression widths, validates
names and selections, and identifies runtime operands. The register packing
path `__pack_bit_register_cast` snapshots operand bits into a UINT, while
`__uint_to_bit_register_value` snapshots and extracts UINT bits. Existing
signed/UINT cast validation enforces equal effective widths, and the signed
conversion path handles native-width edge cases. These are candidates for
reuse, subject to preserving expression type metadata, scope checks, temporary
ownership, evaluation order, and bounds checks.

The UINT/register cast path already supports several static and runtime
selection and expression forms, but not every possible register expression.
Do not claim that every form is supported by the signed cast without testing
it. Runtime ranges require their actual length to be checked at execution;
invalid reached paths must fail while skipped paths remain unevaluated.

## Implementation boundaries

- Require an explicitly sized signed operand or target and matching effective
  width; preserve scalar-bit casts and existing unsigned behavior.
- Respect the existing native INT and UINT limits; test width one and native
  INT width explicitly rather than assuming both native widths are equal.
- Preserve constant folding and runtime behavior, including the sign bit and
  native INT minimum without signed overflow.
- Verify type inference in nested expressions and source-order validation,
  and evaluate dynamic operands exactly once.
- Test both cast directions, round trips, invalid widths, skipped paths, and
  supported selections against actual QCX execution before documenting the
  precise supported subset.
