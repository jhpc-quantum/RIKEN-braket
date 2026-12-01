# Sized signed-integer semantics audit

This investigation supports [issue #670](https://github.com/jhpc-quantum/RIKEN-braket/issues/670). It records the specification evidence before assessing the converter. No implementation behavior or compatibility conclusion is implied by this first stage.

## Stage 1: specification review

The primary references below are the published OpenQASM 3.0 and 3.1 specifications. The relevant passages reviewed here are substantially the same in both versions; this is not a claim that the versions are identical in every respect. A backend may support a subset, so the rules below do not by themselves imply that qasm2qcx must support every example.

### Types and widths

- `int[n]` denotes a signed integer with one sign bit and `n - 1` integer bits. Unsized `int` uses target-dependent precision and remains a distinct type from every specified-width `int[n]` for casting purposes, even if the target happens to use `n` bits. [3.0 integer types](https://openqasm.com/versions/3.0/language/types.html#integers), [3.1 integer types](https://openqasm.com/versions/3.1/language/types.html#integers).
- The type-width expression must be a compile-time constant: the 3.1 text describes type widths as requiring a `const` unsigned integer and illustrates both constant and runtime-dependent sizes. [3.1 compile-time constants](https://openqasm.com/versions/3.1/language/types.html#compile-time-constants). The reviewed 3.0/3.1 integer paragraphs do not explicitly state the minimum `int` width; do not infer it from later live-spec wording without checking version applicability.
- Under the stated two's-complement interpretation for bit conversion, an `n`-bit signed bit pattern represents values from `-2**(n-1)` through `2**(n-1)-1`. For example, an 8-bit pattern `11111111` represents `-1`, and `10000000` represents `-128`. This range and the examples are arithmetic consequences of that representation; the implementation policy for out-of-range assignments is a separate question.
- `array[int[8], 3]` has `int[8]` as its element type, not merely an untyped array of native integers. Both specifications use sized `int` in array examples; the 3.1 text also states that arrays are statically typed. [3.0 arrays](https://openqasm.com/versions/3.0/language/types.html#arrays), [3.1 arrays](https://openqasm.com/versions/3.1/language/types.html#arrays).

### Casts and assignments

- Standard classical types follow C99-like conversion and promotion rules. If a standard-type conversion loses precision because a source value is too large for the target, the specifications describe its exact behavior as implementation-specific and require vendor documentation. This does not justify assuming that all signed overflow or all narrowing wraps. [3.0 casting specifics](https://openqasm.com/versions/3.0/language/types.html#casting-specifics), [3.1 casting specifics](https://openqasm.com/versions/3.1/language/types.html#casting-specifics).
- Same-width `int[n]` and `uint[n]` conversions are expected to preserve bit ordering and satisfy signed-to-unsigned-to-signed and unsigned-to-signed-to-unsigned round trips. For an 8-bit example, `uint[8](int[8](-1))` has value 255, and reinterpreting that bit pattern as `int[8]` gives `-1`. This explicit round-trip expectation must be considered alongside the general implementation-specific conversion statement. [3.0 casting from int/uint](https://openqasm.com/versions/3.0/language/types.html#casting-from-int-uint), [3.1 casting from int/uint](https://openqasm.com/versions/3.1/language/types.html#casting-from-int-uint).
- A cast between `bit[n]` and `int[m]` is permitted when the widths match; the conversion uses little-endian bit ordering and two's-complement signed representation. A width mismatch requires explicit slicing rather than assuming an implicit resize. Thus `int[8](bit[8](...))` should be assessed separately from `int[8](uint[8](...))`; unsized target behavior should not be inferred solely from equality of physical backend widths. [3.0 casting from bit](https://openqasm.com/versions/3.0/language/types.html#casting-from-bit), [3.1 casting from bit](https://openqasm.com/versions/3.1/language/types.html#casting-from-bit).
- Assignment copies the RHS value, and the general classical-instruction description says the LHS and RHS must have the same type. The casting section additionally describes C99-like conversions in assignments. When auditing mixed-type assignments, both passages and the exact source and destination types must be considered; the present review does not assume all explicit casts are implicitly permitted. [3.0 classical instructions](https://openqasm.com/versions/3.0/language/classical.html#generalities), [3.0 casting specifics](https://openqasm.com/versions/3.0/language/types.html#casting-specifics).
- Casts from floating point to integer discard the fractional part following the C99-like rule, with out-of-range results described as implementation-specific. The reviewed text does not settle a backend policy for nonfinite values. [3.0 casting from float](https://openqasm.com/versions/3.0/language/types.html#casting-from-float).

### Expressions and promotions

- Integer arithmetic includes `+`, `-`, `*`, `/`, `%`, `**`, and corresponding compound assignments. Comparisons produce Boolean values. [3.0 integer instructions](https://openqasm.com/versions/3.0/language/classical.html#integers), [3.1 classical instructions](https://openqasm.com/versions/3.1/language/classical.html).
- The specifications say that mixed standard types use C99-like ranking and integer conversions, but the reviewed prose does not enumerate a complete promotion table for every OpenQASM width, unsized type, and literal. In particular, do not assume that an expression's intermediate width must equal its destination width or that C implementation ranks can be applied mechanically without a documented mapping. Preserve the distinction between operand promotion, computation, and conversion back to an assignment destination.
- The 3.0 and 3.1 integer-type sections say bit-level operations cannot be used on unspecified-width types. The classical-instruction bitwise summary explicitly lists `bit`, `uint`, and `angle` but not `int`; the extent of signed bitwise operations therefore needs separate specification investigation before labeling all such forms required or forbidden. [3.0 integer types](https://openqasm.com/versions/3.0/language/types.html#integers), [3.0 classical bits and registers](https://openqasm.com/versions/3.0/language/classical.html#classical-bits-and-registers).
- The reviewed integer-arithmetic section lists operations but does not explicitly define a universal wrapping result or exception policy for signed arithmetic overflow. The C99-like *conversion and promotion* wording alone is insufficient to conclude that every OpenQASM backend must wrap or throw on signed overflow.

### Questions to carry into the converter audit

1. Which declaration, cast, assignment, and array paths retain `n` and distinguish `int` from `int[n]`?
2. Which accepted conversions preserve the same-width signed/unsigned or bit-register round trips, and which are rejected?
3. How do constant folding and runtime QCX lowering differ for out-of-range values and intermediate expressions?
4. Which promotion cases are explicitly defined by the specifications and which need a documented backend interpretation or further upstream clarification?
5. Which operations reject non-native widths, and which accept them without enforcing their declared range?

Stages 2–4 will answer implementation and compatibility questions using code inspection and targeted experiments. No numeric policy for signed narrowing or signed overflow is selected in Stage 1.
