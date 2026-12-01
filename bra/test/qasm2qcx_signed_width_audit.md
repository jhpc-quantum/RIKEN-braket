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

Stages 3–4 will assess QCX representation options, compatibility, and a bounded first implementation. The Stage 2 observations are characterization evidence, not a commitment to preserve out-of-range behavior.
