# Sized signed scalar values: initial design

This document records the Stage 1 design for [#675](https://github.com/jhpc-quantum/RIKEN-braket/issues/675). It is a proposal for implementation and review, not a statement that the converter already implements these semantics.

## Specification and policy

[OpenQASM 3.0](https://openqasm.com/versions/3.0/language/types.html#casting-from-int-uint) and [3.1](https://openqasm.com/versions/3.1/language/types.html#casting-from-int-uint) expect same-width signed/unsigned casts to preserve bit ordering and round trips. Their [casting rules](https://openqasm.com/versions/3.1/language/types.html#casting-specifics) describe the exact result of an out-of-range standard-type conversion as implementation-specific and require vendor documentation. The policy below is a proposed converter choice; it is not asserted as a universal OpenQASM rule for signed arithmetic overflow.

Let `W` be the native QCX `INT`/`UINT` width. The supported sized scalar types use `1 <= n <= W`. A value of `int[n]` is stored as a native QCX `INT` in `[-2**(n-1), 2**(n-1)-1]`, with converter-side `(width, is_sized)` metadata. Unsized `int` remains a separate type and retains its existing native behavior. Explicitly sized `int[W]` and unsized `int` may have the same storage width but are not interchangeable for deciding fixed-width casts.

For **integer-to-signed conversion or assignment to a supported sized scalar**, use the destination-width two's-complement bit pattern: retain the low `n` bits and interpret bit `n-1` as a sign bit. For an integer value `x`, define `u = x mod 2**n`, in `[0, 2**n - 1]`; the stored signed value is `u` when `u < 2**(n-1)`, otherwise `u - 2**n`. This is a conversion policy, not a rule that every arithmetic intermediate wraps at width `n`.

| Destination | Input | Stored result |
| --- | ---: | ---: |
| `int[1]` | `1` | `-1` |
| `int[8]` | `127` | `127` |
| `int[8]` | `128` | `-128` |
| `int[8]` | `255` | `-1` |
| `int[8]` | `-129` | `127` |
| `int[W]` | UINT bit pattern `2**(W-1)` | native `INT_MIN` |

Same-width explicit `int[n](uint[n] value)` performs this bit interpretation. Explicit `uint[n](int[n] value)` retains the low `n` bits, so both signed-to-unsigned-to-signed and unsigned-to-signed-to-unsigned round trips preserve every bit. A cast from a different width, an unsized type, or a bit register is not covered by the same-width guarantee; retain existing checked/unsupported behavior unless separately designed and tested. In particular, do not silently identify `int[W]` with unsized `int` when selecting a cast rule.

Float/complex-to-sized-INT conversions need separate care: the general `:INT:` conversion in `bra::state::to_int` currently uses a C++ floating-to-integer cast without the checked domain validation used by some other paths. Do not assume it safely rejects nonfinite or out-of-native-range inputs. The initial subset should support compile-time real-component values only after explicitly checking finiteness and native representability before truncation and sized conversion; reject runtime float/complex sources unless a safe checked conversion is established first. This restriction would change some currently accepted programs and must be documented. Implicit conversion rules must not be expanded solely by this design.

## Scope and expression safety

The initial implementation should support scalar sized declarations, constants, initializers, ordinary assignments, and explicit matching-width UINT/INT casts. Record width metadata for each sized scalar and its constant counterpart, preserve it through direct scalar reads and cast expressions, and distinguish it from unsized values. Capture widths in declaration scope as already done by #672.

The converter must distinguish a completed typed source expression from a destination conversion. In particular, do not normalize every intermediate at the destination width or assume that `int[8] + int[8]` necessarily has result type `int[8]`. Until signed-width-aware promotions and operations are implemented, reject any newly affected expression or compound assignment whose correct result type or evaluation cannot be established. Existing explicitly unsupported non-native negation, shifts, powers, and mixed signed/unsigned expressions remain rejected unless separately implemented with tests. Any additional restrictions on previously accepted programs must be documented.

Arrays, bit-register casts, general mixed-width expressions and promotions, signed-width arithmetic, and wider-than-native types are outside this initial subset. Do not extend support by dropping width metadata or falling back silently to native arithmetic. Unsized INT operations and UINT modulo behavior must continue to use their existing rules.

## Lowering and failure behavior

For runtime conversion, snapshot the input before modifying a destination. Convert the integer source to UINT using existing rules, mask its low `n` bits, and reconstruct the signed result using the unsigned magnitude strategy recorded in `qasm2qcx_signed_width_audit.md`. When the negative magnitude equals the native `INT_MIN` magnitude, assign `INT_MIN` directly; do not cast it to positive `INT` or negate `INT_MIN`. Use private temporaries and write the final destination only after all input evaluation and required checks succeed.

Constant folding should apply the same mathematical conversion to values the existing parser and converter can represent. Runtime expressions should be evaluated once, and skipped branches or short-circuited operands should not run runtime conversion checks. Static width and type errors are still diagnosed in skipped paths. Constant and runtime results should match for the same representable source value; errors must not leak converter temporaries or leave partially written destinations.

## Test and implementation sequence

1. Add signed-type metadata and conversion helpers, with independent reference calculations for all bit patterns at small widths plus boundary patterns at native width.
2. Integrate scalar declarations, constants, initialization, and assignment, including constant/runtime parity, self-assignment, and skipped paths. Check compatibility for previously accepted out-of-range values.
3. Implement explicit same-width UINT/INT casts and exhaustive small-width round-trip tests, including `int[1]`, signed extrema, `INT_MIN`, unsized and mismatched-width rejection or existing behavior, and runtime aliasing.
4. Validate unsupported expression paths, update user documentation, and run converter and end-to-end QCX tests. Add broader arithmetic or array support only in a separately defined scope.

The Stage 1 design should be revisited if implementation finds that the proposed scalar subset cannot be isolated safely from an existing expression or assignment path.
