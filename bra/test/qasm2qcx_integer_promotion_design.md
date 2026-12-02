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

## Stage 3: candidate promotion design

The following is a **candidate for discussion**, not a conclusion that the
OpenQASM specification mandates a particular mapping. It covers ordinary
binary `+`, `-`, `*`, `/`, `%`, and numeric comparisons only. Separate rules
are needed for other operations, source forms, and unsupported types.

### Assumptions and operand conversion

For the table, assume the converter and backend share a `W`-bit native INT
and UINT, `W >= 8`, and that native INT has range `[-2**(W-1), 2**(W-1)-1]`.
The converter currently limits explicitly sized signed and unsigned integers
to widths `1..W`. Explicitly sized and unsized types remain distinct source
types, including for casts; the candidate chooses computational types for an
operation and does not erase that distinction.

**Candidate P (native promotion):** interpret every supported signed or
unsigned operand narrower than `W` as promoted, preserving its mathematical
value, to native INT. A native-width signed operand uses native INT; a
native-width unsigned operand uses native UINT. Unsized INT and UINT use their
respective native types. For this candidate only, treat supported bare integer
literals in native INT range as native INT. Literal syntax, range, and any
larger-literal policy remain decisions to validate separately. Apply the
ordinary mixed native rule: INT with UINT uses UINT; otherwise both operands
have the same native computational type.

This mapping is motivated by the C integer-promotion pattern in N1256, but
OpenQASM says its rules *mimic* C99 and does not provide this exact arbitrary-
width mapping. Neither the source specification nor the current investigation
establishes this candidate as the only compliant interpretation.

| Source operands | Candidate P operation type | Current behavior for sampled examples |
| --- | --- | --- |
| `int[8]`, `int[8]` with `W > 8` | INT | Rejected |
| `int[8]`, `uint[8]` with `W > 8` | INT | Rejected |
| `int`, `uint[8]` with `W > 8` | INT | INT |
| `int[W]`, `uint[W]` | UINT | UINT |
| `uint[8]`, `uint[8]` with `W > 8` | INT | `uint[8]` with per-operation normalization |
| `uint[8]`, bare `1` with `W > 8` | INT | INT |
| `uint[W]`, bare `1` | UINT | UINT |

For comparisons, the table specifies the operand computation type; the
OpenQASM comparison result is Boolean. This table must not be used as a
blanket rule for bitwise operations, shifts, `**`, or compound assignments.

### Intermediate arithmetic versus storing the result

For an accepted operation, determine both operand conversions and its
intermediate result type from the source expression, without using the
destination width. Perform the arithmetic in that type. Only when assigning
or explicitly casting the completed result apply the destination conversion.
Nested operations repeat this process at each node of the expression tree.
`const` should affect when evaluation occurs, not silently choose a different
type. Signed/unsigned conversions must preserve source values when representable
and use the selected unsigned conversion when the operation type is UINT.

For example, assuming `W = 32` and Candidate P:

| Source | Candidate intermediate and final value | Current converter |
| --- | --- | --- |
| `int[8] a=127; int[8] b=1; int[16] r=a+b;` | INT intermediate `128`; `r = 128` | Rejected |
| Same operands, `int[8] r=a+b;` | INT intermediate `128`; existing `int[8]` destination conversion gives `-128` | Rejected |
| `uint[8] a=255; uint[8] b=1; uint[8] r=(a+b)/uint[8](2);` | INT intermediates `256` and `128`; `r = 128` | `0` |
| `int[8] a=-1; uint[8] b=1; int r=a+b;` | INT intermediate and result `0` | Rejected |
| `int a=-1; uint[W] b=1; bool r=a<b;` | UINT comparison after converting `-1`; `r = false` | `false` in the sampled native case |

The signed destination result `-128` above uses the converter's already
documented low-bit/two's-complement **conversion policy**. It is not a claim
that signed arithmetic overflow is specified to wrap. The UINT example is an
observable incompatibility even though both results fit the final destination.

### Overflow, exceptional cases, and evaluation

One plausible initial backend policy is to retain bra's checked native INT
operations for reached runtime operations, and reject reached constant
operations that cannot be represented in the selected intermediate INT type.
In particular, check addition, subtraction, multiplication, division by zero,
and `INT_MIN / -1` before producing an invalid native value. Corresponding
UINT arithmetic would wrap modulo the selected native UINT width. This is a
**candidate backend policy**, not a statement that C99-like OpenQASM wording
requires exceptions or defines every arithmetic overflow result.

The Stage 2 overflow examples show that the existing converter can emit an
out-of-range literal for folded constant operands while reached runtime native
arithmetic throws a checked bra overflow. Any later implementation must choose
and document whether such constant cases fail during conversion and ensure the
runtime path has the same intended domain and value semantics. It should not
claim identical failure timing: conversion and execution are separate phases.
Static type validation still occurs in skipped branches and empty loops;
runtime arithmetic and index checks occur only on reached paths.

### Other operators require independent decisions

- **Comparisons:** select and convert operand types as appropriate, returning
  Boolean rather than the numeric operand type. Test negative INT against both
  narrow and native UINT, along with constants and array reads.
- **Shifts:** OpenQASM's bit-oriented descriptions, allowed operand types and
  widths, and C's promoted-left rule need separate reconciliation. Existing
  qasm2qcx narrow UINT shifts retain the left width. Candidate P's table does
  not silently replace this behavior.
- **Exponentiation:** C99 supplies no `**` rule. Define source/result types,
  negative exponents, zero exponent, overflow, and intermediate semantics from
  the OpenQASM feature and documented converter choices separately.
- **Compound assignment:** capture the lvalue and any runtime index once,
  determine the operation's operand/result semantics, compute into a private
  intermediate, then convert and write the destination. Confirm the specification
  basis for each operator; do not assume a narrow destination makes every
  intermediate narrow.
- **Unary and bitwise operations:** investigate separately, including the
  distinction between OpenQASM's signed and unsigned bit-operation wording
  and C's unary integer promotions. Bare special `bit`/`bool` values and
  wider-than-native operands are outside Candidate P's table.

### Compatibility alternative and decision required

**Candidate U (preserve narrow UINT):** retain current UINT-only operations at
their existing selected unsigned width while introducing native promotion for
newly supported narrow signed/mixed expressions. This preserves the sampled
`uint[8]` result `0` and avoids an immediate change for existing unsigned-only
programs. It is a *different*, asymmetric interpretation of C-like promotion;
it must be evaluated against OpenQASM rather than described as equivalent to
Candidate P. Mixed cases, comparisons, and nested expressions need a complete
table before Candidate U could be implemented safely.

Candidate P is simpler as a uniform C-style computational model, but changes
documented behavior and may affect nested UINT expressions and their consumers.
Candidate U minimizes immediate disruption, but introduces special cases and
requires a defensible specification interpretation. A versioned or explicit
compatibility mode is another possibility, with additional implementation and
maintenance cost. No option is selected in this stage. Stage 4 should inventory
compatibility, assess migration options, and define a staged implementation
and validation plan before requesting a design decision.

## Stage 4: compatibility and implementation planning

### Where a promotion change can be observable

The table assumes the Stage 3 Candidate P and a 32-bit native INT. The first
row's current behavior was executed with bra in Stage 2; the second and third
rows were inferred from generated QCX masks and comparisons, not independently
executed for this stage. Candidate results are predictions under the stated
model, not observations or claims that OpenQASM mandates that model.

| Example | Current qasm2qcx | Candidate P | Consequence |
| --- | --- | --- | --- |
| `uint[8] a=255; uint[8] b=1; uint[8] r=(a+b)/uint[8](2);` | `r = 0` | `r = 128` | A masked intermediate changes a later arithmetic result. |
| `uint[8] a=0; uint[8] b=1; int r=a-b;` | `r = 255` | `r = -1` | The intermediate signedness affects the value even with a wider destination. |
| `uint[8] a=255; uint[8] b=1; bool r=(a+b)==uint[8](0);` | `r = true` | `r = false` | A changed intermediate can select a different control-flow path. |

Additional audit points include casts and initializers that consume an
intermediate's type, comparisons and logical conditions, loop bounds and
indices, array elements and assignments, gate parameters, built-in functions,
shifts, powers, and compound assignments. They are potential impact areas;
the table does not prove that each existing path will change. For example,
the current [converter documentation](../qcx/qasm2qcx.md) explicitly gives
width-dependent rules for UINT operations, shifts and powers. Any changed
operator must be reviewed against its own OpenQASM wording, not just against
the ordinary arithmetic table.

The current implementation resolves UINT expression metadata and operand
types at multiple call sites. `__integer_result_type` and
`__integer_operand_info` participate in more than ordinary arithmetic, while
`__uint_expression_type` and `__normalize_uint_storage` are also used in
individual lowering paths. Therefore, replacing one helper or deleting masks
globally would not establish a coherent policy. Audit both the side-effect-free
type/loop-validation path and the emitted expression path for every supported
consumer, including constant folding, before enabling a new model.

### Migration options to review

None of these options is selected by this document:

1. **Replace the default semantics.** Adopt a reviewed uniform promotion
   model and update all affected consumers together. Existing programs can
   silently change results, including conditions, so a release note, concrete
   before/after examples, and a migration period appropriate to the project
   would be needed. Adding only a destination cast does not generally recover
   an old wrapped *intermediate*: the cast or equivalent normalization must
   occur at the appropriate expression boundary, and its behavior must be
   tested in the selected semantics.
2. **Explicit compatibility selection.** Offer a reviewed legacy mode and a
   separately named new mode, with an unambiguous default, scope, CLI/API
   behavior, and diagnostics. Tests and documentation must cover both models;
   all expression consumers must use the selected model consistently. This
   avoids silent switching only if the default and configuration are clearly
   communicated, and it adds continuing maintenance cost. No such option or
   default is implemented or proposed as already approved.
3. **Preserve existing UINT-only semantics.** Investigate Candidate U or a
   deliberately limited signed-only extension. This avoids changing sampled
   UINT-only programs, but requires explicit rules for mixed signed/unsigned
   expressions and a specification-based justification for any asymmetry.
   A partial design must reject ambiguous constructs rather than silently
   label them with an inappropriate native type.

An upstream clarification or further specification analysis may change the
assessment. The OpenQASM language version alone should not be assumed to be a
usable mode selector: whether it distinguishes these semantics has not been
established. A diagnostic or opt-in mode also must not imply that an unreviewed
behavior is guaranteed by the specification.

### Proposed implementation sequence after design agreement

1. **Resolve the policy and scope.** Review the OpenQASM/C99 evidence, choose
   the rank mapping, literal rules, ordinary integer operation types, overflow
   and destination conversion policy, and migration approach. Record which
   operator families remain unsupported. Establish an explicit compatibility
   decision for the already documented UINT behavior before changing it.
2. **Fix or separately track checked constant arithmetic.** Stage 2 found that
   selected constant-operand native overflow expressions emit an out-of-range
   QCX literal and fail in bra parsing, while the corresponding runtime
   operations reach checked bra arithmetic. Characterize fully constant
   declarations, signed endpoints, zero division, and skipped contexts; decide
   and test diagnostics and timing separately. This can be an independent bug
   fix and does not require selecting Candidate P or U.
3. **Add shared expression typing without changing default behavior.** Carry
   signedness, width, sizedness, and selected computational type through
   declarations, array reads, casts, temporaries, and nested expressions.
   Keep runtime lowering and static validation aligned, including loop
   iterators and declaration-scope shadowing. Add non-emitting type tests and
   preserve existing restrictions until the selected semantics are wired in.
4. **Implement a bounded ordinary arithmetic subset.** Enable reviewed signed
   and mixed cases with checked native operations, explicit operand conversion,
   and conversion only when writing a destination. If the chosen policy changes
   UINT behavior, implement the agreed selection/migration mechanism before
   exposing that change, and update affected UINT paths as one coherent unit.
   Reject intermediates not safely representable by the selected backend
   rather than silently wrapping signed operations.
5. **Expand by operator and consumer.** Address comparisons, compound
   assignments, shifts, powers, unary/bitwise operations, arrays, loops, and
   built-in functions in separately reviewed increments. Preserve evaluation
   order, captured lvalue indices, short-circuiting, static validation, and
   temporary ownership. Follow each operator's documented semantics instead
   of assuming all use the binary-arithmetic rule.
6. **Document and release the selected behavior.** Update examples, API/CLI
   documentation, compatibility notes, and the parent checklist. Keep old and
   new behavior clearly labeled if both are supported; remove compatibility
   mechanisms only by an explicit later project decision.

This sequence proposes no bra instruction. Checked native INT and wrapping
native UINT operations are available today, but cases needing results or
operands beyond native width may require additional representation or backend
work; reject them until a separately reviewed solution exists.

### Validation plan

- Use an independent integer model for each approved policy and compare both
  inferred intermediate types and final values. Test constant operands,
  runtime operands, and constant declarations, including source widths `1`,
  `8`, `W-1`, and `W`, sized versus unsized types, and integer literals.
- Cover `0`, `-1`, signed extrema and adjacent values, UINT extrema, sign
  boundaries, destination narrowing, unsigned wrap, division and remainder
  by zero, `INT_MIN / -1`, and intermediate overflow before a later operation.
  Distinguish conversion failures from arithmetic failures and check constant
  and runtime outcomes without requiring them to fail at the same phase.
- Exercise nested expressions, comparison outcomes, casts, scalar and array
  assignments, runtime indices and self-reference. Verify each source and
  destination index is evaluated once, temporary state is restored, and
  rejected conversion does not produce partial CLI output.
- Test reached paths as well as skipped branches, short-circuit operands, and
  empty loops. Static invalid types remain errors even when execution is
  skipped; runtime failures must not be raised for unreachable operations.
- Run representative emitted QCX programs with bra, including downstream
  control flow where applicable, alongside converter unit tests.
  Test each supported compatibility policy and backend configuration; do not
  extrapolate a single host's 32-bit results to other widths.

## Stage 5: review and recommendation

The Stage 4 subtraction and nested-comparison examples, previously inferred
from generated QCX, were also executed on the same 32-bit native bra build.
They produced `255` and Boolean `1`, respectively, as predicted for current
qasm2qcx. The Stage 2 nested-division example produced `0`. The characterization
script now includes both additional examples and can reproduce those outputs.

For a separate illustrative C99 comparison on this host, a small C program
using `uint8_t` operands produced `128`, `-1`, and `0` for the corresponding
division, subtraction, and comparison expressions. This validates only those
examples under that C implementation; it is not a proof of the correct
OpenQASM rank mapping or a substitute for choosing the converter's semantics.

The review found no basis to select a general promotion policy immediately.
**Recommendation:** retain the existing documented converter behavior and
restrictions while resolving the OpenQASM rank and operator questions. Candidate
P is a useful uniform C-style model to investigate; Candidate U is a useful
compatibility comparison but needs a complete, specification-supported mixed
table. Neither is approved by this document. Do not quietly change UINT-only
behavior as a side effect of adding signed support, and do not present either
candidate as conclusively required or permitted by the specification.

Before selecting a migration approach, resolve or seek clarification on:

- How C99-like ranks and integer promotions map to arbitrary sized OpenQASM
  integers, including same-width narrow operands, literals, and unsized types.
- Whether OpenQASM's bit-oriented `uint[n]` rules establish different result
  widths for particular operators; check comparisons, shifts, and `**`
  independently rather than generalizing from one arithmetic example.
- How to reconcile the assignment wording with the conversion rules for the
  project's supported implicit conversions, and how to document the backend's
  chosen overflow and out-of-range conversion policies.
- Whether a compatibility mode is desirable after the intended behavior is
  established, including its default, API/CLI interface, and maintenance cost.

The most immediately actionable follow-up is a **separate investigation or
bug issue for constant native signed arithmetic boundaries**: Stage 2 observed
out-of-range folded literals for `INT_MAX + 1` and `INT_MIN / -1`, whereas
runtime operands reached checked bra overflow. Confirm the intended constant
and runtime behavior, including skipped paths, before making a fix. This work
does not require selecting Candidate P or U and should not be described as a
complete solution to the promotion problem.

After that, obtain the needed specification interpretation and a project
decision on compatibility. Then turn the agreed result-type table and the
implementation and validation plan above into focused implementation issues.
This audit makes no converter or bra behavior changes, introduces no migration
mode, and does not close the parent issue's broader integer-semantics items.
