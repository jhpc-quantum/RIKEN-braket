# Integer promotion design (#689)

This document records the evidence and design work for sized and unsized
signed and unsigned integer expressions. Stage 1 is a specification review;
it does not select a promotion policy or change converter behavior. The
earlier [signed-width audit](qasm2qcx_signed_width_audit.md) remains useful
background, but its historical converter observations predate subsequent
scalar and array changes.

## Terminology

- **Declared type** includes signedness, width, and whether the width was
  explicitly specified. A stored value has already undergone any conversion
  required by its declaration or a later assignment.
- **Promotion** converts an operand for an operation. **Intermediate type**
  is the result type selected for that operation, independently of where the
  result is later stored.
- **Destination conversion** converts a completed expression to the type of
  its assignment or initializer. **Arithmetic overflow** concerns the operation
  itself and must not be conflated with an out-of-range destination conversion.
- `W` denotes the target native QCX INT width in examples. Unless explicitly
  stated, no particular W or ranking of OpenQASM types is assumed here.

## OpenQASM evidence

1. Both published OpenQASM 3.0 and 3.1 describe signed and unsigned sized
   integers. Unsized integer precision is target-dependent, and unsized types
   are distinct from specified-width types for casting. The 3.1 integer text
   also says bit-level operations cannot be used on unspecified-width types.
   See [3.0 integers](https://openqasm.com/versions/3.0/language/types.html#integers)
   and [3.1 integers](https://openqasm.com/versions/3.1/language/types.html#integers).
2. Both versions say standard classical types follow rules that mimic C99 for
   promotion and conversion, and that integer conversion ranks mimic C99.
   They describe conversion of the lesser type to the greater type in mixed
   binary operations. This prose does not itself enumerate a rank table for
   every `int[n]`, `uint[n]`, unsized type, and literal. See
   [3.0 casting specifics](https://openqasm.com/versions/3.0/language/types.html#casting-specifics)
   and [3.1 casting specifics](https://openqasm.com/versions/3.1/language/types.html#casting-specifics).
3. Both versions specify that the exact behavior of a precision-losing standard
   type conversion whose value exceeds the target's range is implementation
   specific and must be documented. This is a conversion rule; it does not by
   itself prescribe wrapping or exceptions for arithmetic overflow. See the
   same casting sections and [3.1 casting from int/uint](https://openqasm.com/versions/3.1/language/types.html#casting-from-int-uint).
4. Classical instructions describe assignment as copying a value and say the
   two sides must have the same type, while casting specifics discuss C99-like
   conversion in assignments. The permitted implicit-assignment subset needs
   an interpretation that considers both passages. See
   [3.0 generalities](https://openqasm.com/versions/3.0/language/classical.html#generalities)
   and [3.1 generalities](https://openqasm.com/versions/3.1/language/classical.html#generalities).
5. OpenQASM lists integer `+`, `-`, `*`, `/`, `%`, `**`, their compound
   assignments, and integer comparisons. Its comparison result is Boolean.
   The reviewed integer instructions do not give a complete per-width result
   or overflow table. See [3.0 integers](https://openqasm.com/versions/3.0/language/classical.html#integers)
   and [3.1 classical instructions](https://openqasm.com/versions/3.1/language/classical.html#integers).
6. The published bit-operation summaries specifically discuss classical
   registers, `bit`, `uint`, and `angle`; the integer type text also limits
   bit-level operations on unsized types. Signed bitwise and shift support
   should therefore be assessed separately from ordinary arithmetic, including
   version-specific wording. See [3.0 classical bits and registers](https://openqasm.com/versions/3.0/language/classical.html#classical-bits-and-registers)
   and [3.1 classical instructions](https://openqasm.com/versions/3.1/language/classical.html#classical-bits-and-registers).
7. Both versions describe scalar literals as `const`. The 3.1 constant
   expression section states that a constant-only operator expression has the
   same underlying result type as the corresponding non-`const` expression.
   The reviewed literal paragraphs do not provide a complete rank/range table
   for all integer literal spellings and values. See
   [3.0 literals](https://openqasm.com/versions/3.0/language/types.html#literals),
   [3.1 literals](https://openqasm.com/versions/3.1/language/types.html#literals),
   and [3.1 compile-time constants](https://openqasm.com/versions/3.1/language/types.html#compile-time-constants).

## C99 comparison, not an automatic OpenQASM mapping

The [C99 TC3 committee draft N1256](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n1256.pdf)
is a primary reference for the comparison, not a claim that every C rule is
directly normative for OpenQASM:

- Section 6.3.1.1 describes integer ranks and promotions. Eligible types are
  promoted to `int` if it represents all their values, otherwise to `unsigned
  int`; promotion preserves value and sign.
- Section 6.3.1.8 applies the integer promotions before the usual arithmetic
  conversions. It then considers matching types, rank, signedness, and the
  ability of the signed type to represent the unsigned type's values.
- Sections 6.5.3.3 and 6.5.7 specify promotions for C unary operators and
  shifts; the C shift result type follows the promoted left operand. OpenQASM
  has its own bit-operation descriptions, so this comparison does not by
  itself resolve its `uint[n]` shift behavior.
- C99 has no `**` operator. Its C conversion rules cannot, on their own,
  determine OpenQASM exponentiation's result type or error behavior.
- C99's signed overflow and invalid-operation rules do not establish that
  OpenQASM mandates C undefined behavior, wrapping, or a bra exception. A
  converter policy and its specification basis must be stated separately.

## Decisions and questions for later stages

1. What rank mapping, if any, should relate every supported `int[n]` and
   `uint[n]` to native INT/UINT? Does it apply even when both operands have the
   same narrow type? What happens when W varies across converter and backend?
2. How should explicitly sized `int[W]` and unsized `int` relate for expression
   promotions while remaining distinct for casting? What are the types and
   representable ranges of decimal, hexadecimal, and other integer literals?
3. What are the intermediate type and overflow policy for each supported
   arithmetic operation? How are conversion and narrowing applied only after
   a completed RHS, including compound assignment and array writes?
4. Which rules for comparisons, shifts, power, unary operations, and built-in
   functions are actually specified, and which need independent choices?
5. Which existing unsigned-width behavior would change under a C-like model?
   How should existing users migrate, and should differing behaviors be a
   compatibility option, a versioned change, or a deliberate maintained rule?
6. How will constant evaluation and runtime bra execution agree for all
   supported boundaries, including `INT_MIN / -1`, skipped paths, and values
   outside native INT? Which cases require rejection or broader storage?

Subsequent stages will characterize current behavior, compare candidate
tables against these sources, and produce a recommendation and validation plan.

## Stage 2: current behavior on one host

The reproducible script `qasm2qcx_integer_promotion_characterization.py` was
run with a 32-bit native QCX INT/UINT and the local `bra/bin/bra`. For each
paired example, `constant` means the two operands are declared `const`, while
`runtime` means they are variables; the result destination is a runtime
variable in both cases. Successful outputs below are from executing the emitted
QCX with bra, not merely inspecting converter output. A rejection is from the
converter. This characterizes particular examples, not all input values or
all target builds.

| Example | Constant operands | Runtime operands |
| --- | --- | --- |
| `int[8](127) + int[8](1)` using declared operands | Rejected: non-native signed scalar arithmetic | Same rejection |
| `int[8](-1) + uint[8](1)` using declared operands | Rejected: non-native signed scalar arithmetic | Same rejection |
| native `int(-1) + uint[8](1)` | `0` | `0` |
| native `int(-1) + uint[W](1)` | `0` | `0` |
| `uint[8](255) + uint[8](1)` | `0` | `0` |
| `(uint[8](255) + uint[8](1)) / uint[8](2)` | `0` | `0` |
| `uint[8](255) > uint[8](1)` | `1` | `1` |
| `int[8](-1) < int[8](1)` | `1` | `1` |
| native `int(-1) < uint[W](1)` | `0` | `0` |
| `uint[8](128) << uint[8](1)` | `0` | `0` |
| `int[8](1) << int(1)` | Rejected: non-native signed width | Same rejection |
| `uint[8](16) ** uint[8](2)` | `0` | `0` |
| `int[8](2) ** int(2)` | Rejected: non-native signed width | Same rejection |
| native `INT_MAX + 1` | Converter emits an out-of-range INT literal; bra reports `bad lexical cast` | bra reports `std::overflow_error` |
| native `INT_MIN / -1` | Converter emits an out-of-range INT literal; bra reports `bad lexical cast` | bra reports `std::overflow_error` |

The script declares operands rather than using the display expressions as
literal source code; the `int[8](...)` and `uint[8](...)` notation in the table
identifies operand types and values. For both overflow examples the constant
case was folded to `LET R1 := 2147483648` on this host. The runtime case
emitted native checked arithmetic. Thus both reached programs failed in bra,
but at different points and with different diagnostics. These observations
do not establish behavior in every constant-expression context, in skipped
paths, or on other builds. They merit a separate assessment before any claim
that constant and runtime diagnostics agree.

An `int[8]` compound addition was rejected with either constant or runtime
source values. `array[int[8], 2]` element addition assigned to `int[16]` was
also rejected. A reached `uint[8]` compound addition `255 += uint[8](1)`
produced `0`; an unreachable native signed overflow left its destination at
`7`. These examples do not settle the promotion or overflow design.

Reproduce conversion and execution on a bra build whose native integer width
matches the converter host:

```sh
python3 bra/test/qasm2qcx_integer_promotion_characterization.py --bra bra/bin/bra
```

Omitting `--bra` reports converter acceptance and rejection only. The script
is a characterization tool, not a test of expected semantics. It refuses to
report MPI startup failures as meaningful program execution results.
