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

No numeric policy for signed narrowing or signed overflow is selected in Stage 1.

## Stage 2: current converter behavior

The following are observations of the converter at commit `d838e02` (which has the same converter implementation as its `master` parent), using Python 3.10, `openqasm3` 1.0.1, and a 32-bit native C `int`/`unsigned int` host. The observations do not describe other platforms or every AST path. The parser rejects some source text before the converter sees it; such errors are identified separately.

### Storage and type information

- The converter retains OpenQASM source-type ASTs for declarations and uses them in selected checks, but allocates native QCX `INT` for both scalar and array `int` values without per-element signed-width metadata or a narrowing instruction (`__declare_classical_variable` in `bra/qcx/qasm2qcx.py`). Constant `int` values likewise use the integer constant map, without the unsigned type's separate width metadata. Some paths consult the original declaration or cast AST using `__native_signed_operand`.
- The sample `int[8] a = 128;` converts to `VAR A1 INT; LET A1 := 128`. Similarly `int[8] b = -129;` converts and stores `-129`. On this 32-bit backend both values are outside the representable `int[8]` range but fit native `INT`. A `const int[8] A = 128; int out = A;` folds to `LET OUT7 := 128`. An 8-bit cast of the same `INT` value, whether constant or runtime, also retains `128` in these examples.
- `array[int[8], 2] v = {128, -129};` emits native `INT` elements with those values; `v[i] = 128` likewise emits an indexed native `INT` assignment. `for int[8] item in v` is accepted for a tested array and reads the native stored elements. These examples establish missing width enforcement in these paths, not a complete audit of all array operations.
- A dynamic size in `int n = 8; int[n] a = 1;` was accepted and emitted ordinary `INT` storage without evaluating `n` as a declaration width. Adding `int b = -a;` subsequently produced `NoVariableNameException` while attempting to resolve that width as a constant. This is inconsistent validation between paths; the Stage 1 review establishes that a runtime variable is not a valid type width. `int[100] a = 1;` was also accepted on this native-32-bit backend, without evidence that 100-bit storage is implemented. `int[0]` was rejected by the installed parser before converter handling. Positive constant-width declarations such as `const int N = 8; int[N] a = 128;` were accepted, but the 8-bit value range was still not enforced.

### Operations, casts, and diagnostics

| Example | Observed conversion | Interpretation |
| --- | --- | --- |
| `int[8] a=127; int[8] b=1; int[8] c=a+b;` | Native `INT` temporaries and addition, followed by a native assignment; execution produced `128`. | No 8-bit normalization/check at the assignment in this example. The standard's exact conversion behavior for out-of-range values needs the separate policy analysis from Stage 1. |
| `int[8] a=127; a+=1;` | Emits `LET A1 += 1`. | Native overflow checking does not itself enforce 8-bit range. |
| `int[8] a=-1; uint[8] b=1; int c=a+b;` | `UnsupportedOpenQASMError`: mixed signed/unsigned expression with a non-native signed width. | Explicitly rejected rather than silently selecting a native signed promotion. |
| `int[8] a=-1; int b=-a;` | `UnsupportedOpenQASMError`: unary negation of an integer with a non-native signed width. | Explicit rejection; a negative literal in a declaration is a separate path and can be accepted. |
| `int[8] a=1; int b=a<<1;` or `int b=a**2;` | `UnsupportedOpenQASMError` for the non-native signed-width shift or power. | These operations have explicit width checks. |
| `int[8] a=-1; int b=~a;` | Emits native `INT` complement via `^= -1`. | This tested path uses native representation; whether signed bitwise operations are specified for this form needs the Stage 1 follow-up. |
| `uint[8] u=255; int[8] a=int[8](u);` | `UnsupportedOpenQASMError`: fixed-width signed cast from uint. | Same-width signed/unsigned round-trip conversion is not implemented through this cast. The tested `int[32](uint[32](...))` was also rejected on this host. |
| `uint[8] u=255; int a=int(u);` | Emits `:INT:U1` and succeeds for this representable value. | Unsized cast uses checked native conversion, not fixed-width bit reinterpretation. `int(uint(4294967295))` generates a runtime conversion that exceeds 32-bit signed range. |
| `bit[8] b="11111111"; int[8] a=int[8](b);` | `UnsupportedOpenQASMError`: whole bit register in scalar expression. | Same-width bit-register-to-signed cast is not supported in this direct form. |
| `int[8] a=-1; bit[8] b=bit[8](a);` | `UnsupportedOpenQASMError`: unsupported bit cast in loop expression. | The reverse direct signed-to-bit-register cast is also rejected in this example. |

The signed/unsigned conversion restriction appears in `visit_Cast`; `__integer_result_type` and `__native_signed_operand` perform the mixed-expression checks. The regression suite already tests several explicit rejections, including fixed-width signed casts, mixed signed/unsigned expressions, and non-native signed shifts and powers (`bra/test/test_qasm2qcx.py`). It also tests normal in-range integer array values (`bra/test/qasm2qcx_integer_array_numerical.py`). These tests do not establish that out-of-range signed-width values are correctly handled.

### Runtime confirmation

The following source was converted and run with the local release `bra`, adding QCX `PRINTLN` instructions for `a`, `b`, `v[0]`, `v[1]`, `r`, and `sum`:

```qasm
OPENQASM 3.0;
int[8] a = 128;
int[8] b = -129;
array[int[8], 2] v = {128, -129};
int n = 8;
int[n] r = 42;
int[8] p = 127;
int[8] one = 1;
int[8] sum = p + one;
```

The emitted storage was native `INT`; observed output was `128`, `-129`, `128`, `-129`, `42`, `128`, respectively. The dynamic-width declaration is included as a characterization of current acceptance, not as valid specification-conforming OpenQASM. All results reflect this specific host and `bra` build. This experiment exercises the actual runtime; the remaining table entries characterize conversion output or errors rather than claiming independent execution of every case.

### Audit boundaries

The current behavior has both explicit unsupported cases and silent width loss. Out-of-range source conversions can be implementation-specific under the reviewed specification, so the concrete defect is not that the converter chose the wrong wrapping result; rather, these paths do not enforce or consistently validate the declared type width or document a coherent per-width conversion policy. The 8-bit values above cannot be represented as values of that declared type. Dynamic-width acceptance and same-width round-trip omissions are separate findings.

The Stage 2 observations are characterization evidence, not a commitment to preserve out-of-range behavior.

## Stage 3: representation and compatibility assessment

### Available QCX building blocks

QCX `INT` is a native signed C++ `int`, and `UINT` is the corresponding native unsigned type. QCX does not encode an OpenQASM width in either declaration. `UINT` arithmetic wraps at native width; `:UINT:INT` converts modulo that width; `:INT:UINT` is a checked numerical conversion and cannot reinterpret a UINT above `INT_MAX`. QCX supplies masks, shifts, integer comparisons, conditional jumps, and assertions. Native signed `+=`, `-=`, `*=`, and `/=` have overflow checks. See [bra's UINT documentation](../../docs/bra.md#unsigned-integers) and its `LET` instruction documentation.

One possible design is to keep values as native `INT` together with converter-side metadata `(width, is_sized)`, and use private `UINT` temporaries when bit-level reconstruction is needed. For `1 <= n <= W` on a `W`-bit backend, all two's-complement `int[n]` values fit native `INT`. Retaining whether a type was explicitly sized is necessary even when `n == W`, because the specification distinguishes sized and unsized types for casting. Width metadata would need to follow declarations, constants, scalar and array reads, casts, temporaries, iterator bindings, and scope/shadowing; attaching it only to destination variables would lose information in nested expressions.

An alternative is to keep each `int[n]` as a `UINT` bit pattern and interpret it as signed where required. That makes masking and bitwise casts natural, but existing signed comparisons, division, printing, `INT` indices, and gate parameters would need conversions or new lowering. Neither representation was selected by this investigation. Both require a defined policy for intermediate result types, narrowing, and overflow.

### Same-width unsigned-to-signed reconstruction

For a `UINT` bit pattern `u` and target width `n`, a possible lowering is:

1. Copy `u` to a private UINT and mask it to `n` bits, with `mask = 2**n - 1`.
2. If the masked value is less than `sign = 2**(n-1)`, convert it to `INT`: it fits.
3. Otherwise compute the negative magnitude in UINT as `(mask XOR u) + 1`.
4. If that magnitude equals the native `INT_MIN` magnitude at `n == W`, assign `INT_MIN` directly. Otherwise convert the magnitude to `INT` and multiply by `-1`.

The reverse direction can use `:UINT:signed_value` followed by an `n`-bit mask. This sketch avoids unchecked UINT-to-INT narrowing, negating native `INT_MIN`, and forming `2**W` in native storage. At `n = 1`, the two bit patterns map to `0` and `-1`; at native width the minimum requires the special path. Temporary variables must be private and released, and emitted checks and writes must respect control flow and aliasing.

**Experiment:** a hand-written QCX generator exercised this unsigned-to-signed sketch with 14 boundary and nearby bit patterns at widths 1, 8, and 32 on the local native-32-bit `bra`. Its results matched the independent integer model `u` for `u < sign`, otherwise `u - 2**n`, including `INT_MIN` and `-1`. This is evidence that existing QCX instructions can express these sample conversions, not a proof of correctness across every width, backend, expression, or aliasing case. The existing signed-power lowering also reconstructs a signed result from an unsigned magnitude with a native-minimum special case (`__emit_power_expression` in `bra/qcx/qasm2qcx.py`), providing a related implementation pattern.

### Widths, promotions, and intermediate arithmetic

- A width validator analogous to `__unsigned_integer_type` could capture a constant width once in declaration scope, retain sizedness, and reject runtime widths and unsupported widths. Limiting an initial implementation to `1 <= n <= W` is a backend subset choice, not an OpenQASM-wide limit. Width one, native width, constant declarations, shadowing, casts, and loop metadata need explicit coverage.
- Storage conversion and expression typing must be designed separately. For example, `int[8]` operands do not establish that every intermediate must be computed at 8 bits; promotions must be resolved before deciding the result type. Conversion at the destination then follows a documented narrowing policy. Stage 1 found no basis for assuming universal signed wrapping.
- Checked native arithmetic is insufficient if a promoted expression mathematically needs an intermediate wider than native `INT` even though a later result might fit; silently overflowing and then checking is invalid. The supported subset should either prove intermediates representable, compute safely in suitable unsigned or multiword storage, or reject cases it cannot implement. Signed division's `INT_MIN / -1` case and skipped paths also need to retain their existing safe behavior.
- Array reads, writes, and iterator values must preserve element width and type through runtime selection. Index capture and RHS evaluation must precede final writes where needed to preserve aliasing and error behavior. Conversion and validation must not execute on skipped runtime paths, while invalid static types and widths should be diagnosed consistently.

### Compatibility and scope

Replacing previously accepted native-width behavior with width validation, narrowing, or rejection can change results or reject programs. In particular, the Stage 2 examples that store `128` in `int[8]` currently succeed; a correct declared-width implementation cannot leave that as an 8-bit signed value. The exact treatment of out-of-range standard-type conversion is an implementation policy to decide and document, constrained by the explicit same-width signed/unsigned round-trip expectation. A migration note and focused tests would make the change reviewable. Literal and constant-folding behavior must agree with reached runtime behavior where the same policy applies.

The direct same-width UINT/INT conversion sketch suggests that no new bra instruction is necessary for that specific subset, but it does **not** establish that all signed-width arithmetic, bit-register casts, arbitrary-width values, or promotions can be supported without bra or QCX changes. For `n > W`, a native `INT` representation is insufficient; multiword support or explicit rejection would be a separate decision. Cross-platform generated QCX also continues to assume compatible converter-host and backend integer widths.

This stage does not implement or promise a general signed-width design.

## Stage 4: recommendation

### First follow-up: validate specified signed-integer widths

Start with a focused converter issue to validate `int[n]` widths consistently, before implementing sized signed values or changing numeric conversions. The Stage 2 examples show that a runtime width can currently be accepted in one context and fail only when a later operation inspects it. A shared width-resolution foundation can address this inconsistency independently of the still-unresolved narrowing and promotion design.

Proposed scope and acceptance criteria:

1. Define a shared signed-width resolver that distinguishes unsized `int` from explicitly sized `int[n]`. Require a supported compile-time integer width; for the first implementation, accept `1 <= n <= W`, where `W` is the converter host's native QCX integer width, and explicitly reject larger widths. This is a documented backend limit, not a general OpenQASM width limit. The positive-width rule and acceptance of signed constant width expressions should be checked against the targeted specification version and current parser behavior before finalizing the policy.
2. Apply validation consistently to scalar and array declarations, constants, explicit cast targets, and supported `for` iterator types. Resolve declaration widths in declaration scope and preserve them against later shadowing; do not treat a runtime variable or loop iterator as a valid type-width constant. Audit other type-bearing paths instead of assuming this list is exhaustive.
3. Preserve current native `INT` value representation and existing operation restrictions. This issue would **not** implement signed narrowing, same-width bit reinterpretation, signed-width-aware promotions, or non-native signed arithmetic. In particular, passing width validation must not be described as enforcing the declared signed value range.
4. Add tests for widths 1, `W`, `W + 1`, zero/negative where parser-representable, unsized types, constant expressions, runtime names, loop iterator shadowing, declarations, arrays, constants, casts, and loop types. Distinguish parser errors from converter diagnostics. Validate static types in skipped/empty paths without executing runtime operations, and ensure failed conversion does not leave reusable converter state corrupted.
5. Update the supported-subset documentation and explain the compatibility change: previously accepted invalid or unsupported widths, such as `int[n]` with runtime `n` or a width above `W`, would be rejected earlier. Do not claim full OpenQASM signed-width support after this issue.

This recommendation requires no new QCX instruction for width validation itself. It is an implementation proposal, not a conclusion that every valid OpenQASM `int[n]` must fit the native backend. If examination of the grammar or type rules shows that an example is invalid for a reason other than width, tests should target the correct layer and diagnostic.

### Subsequent work

After the validator, separately design and implement:

1. **Width-aware values and conversion policy:** propagate signed type metadata through constants, temporaries, declarations, expressions, array elements, iterator scopes, and casts. Define and document behavior for out-of-range narrowing and same-width signed/unsigned round trips. Metadata alone must not be advertised as full semantics.
2. **A bounded cast subset:** consider explicit same-width `uint[n]`/`int[n]` round trips for `1 <= n <= W`, using checked reconstruction such as the Stage 3 sketch. Handle constants and runtime values consistently and test native minimum, sign boundaries, control flow, and aliasing. Assess bit-register casts separately rather than assuming they come for free.
3. **Promotions and signed arithmetic:** resolve the targeted OpenQASM rules for width/rank and backend policy before changing intermediate operations, assignments, comparisons, shifts, powers, or arrays. Add tests for cases whose intermediate exceeds native range, and explicitly reject unsupported cases rather than producing silent wrong results.
4. **Broader widths and remaining types:** evaluate whether wider-than-native signed integers, arrays, iteration, or other contexts justify multiword storage or new bra/QCX capabilities. No such backend change is established as necessary by the present assessment.

These follow-ups may be split differently after implementation details are reviewed. Their order makes the immediate validation defect independently actionable while leaving the consequential numeric semantics for a deliberate design.
