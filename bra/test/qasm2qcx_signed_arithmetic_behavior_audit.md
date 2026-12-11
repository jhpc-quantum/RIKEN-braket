# Sized signed arithmetic: current behavior

This Stage 1 assessment supports issue #788. It records representative converter
behavior on the current host, where native QCX INT is 32 bits. Acceptance does
not by itself establish OpenQASM conformance or define a future result type.
The earlier [signed-width audit](qasm2qcx_signed_width_audit.md) and
[scalar design](qasm2qcx_signed_scalar_design.md) contain the specification
review and existing conversion policy.

The examples below use `OPENQASM 3.0;`. `a`, `b`, and `r` are declared in
source order; the cases are independent.

| Declarations and operation | Current converter result |
| --- | --- |
| `int[8] a=3; int[8] b=4; int r=a+b;` | Rejects non-native signed scalar arithmetic. |
| `const int[8] a=3; const int[8] b=4; const int r=a+b;` | Rejects with the same non-native-width restriction. |
| `int[8] a=3; int r=a+1;` | Rejects; a literal operand does not remove the restriction. |
| `int[8] a=3; int[16] b=4; int r=a+b;` | Rejects non-native signed scalar arithmetic. |
| `int[8] a=-1; uint[8] b=2; int r=a+b;` | Rejects non-native signed scalar arithmetic. |
| `int[8] a=-1; int r=-a;` | Rejects non-native signed scalar negation; the analogous constant case is also rejected. |
| `int[8] a=3; int r=a*2;` (also `/`, `%`, `<<`, `&`) | Rejects non-native signed scalar expressions in the probed forms. |
| `int[8] a=3; a+=4;` | Rejects compound assignment to a narrow signed scalar. |
| `int[32] a=3; int[32] b=4; int r=a+b;` | Accepts and emits native QCX INT addition. |
| `int a=3; int b=4; int r=a+b;` | Accepts and emits native QCX INT addition. |
| `int[32] a=3; uint[32] b=4; a+=b;` | Rejects this sized signed/UINT compound assignment. |
| `int[8] a=3; int[16] b=4; bool r=a<b;` | Accepts this signed comparison. |
| `int[8] a=-1; uint[8] b=1; bool r=a<b;` | Rejects mixed signed/unsigned comparison with a narrow signed value. |
| `int[8] a=128; int[8] b=a;` | Accepts ordinary conversion/assignment; the documented conversion stores `-128`. |
| `array[int[8],1] a={1}; int[8] r=a[0];` | Accepts a direct element read and destination-width conversion. |
| `array[int[8],1] a={1}; int r=a[0]+1;` | Accepts and emits native INT addition; its promotion semantics need separate assessment. |
| `array[int[8],1] a={127}; int[8] r=a[0]+1;` | Rejects a sized signed scalar assignment from this array expression. |
| `int[8] a=1; if(false) { int r=a+1; }` | Rejects the unsupported expression even in a skipped branch. |

Constant native INT overflow such as `const int a=2147483647; const int r=a+1;`
is rejected with `InvalidIntegerArithmeticException`. The corresponding runtime
expression converts to checked QCX INT addition and fails only if execution
reaches it. Constant `1/0` is rejected by the converter; runtime division by a
zero operand is emitted and checked by bra when reached. These observations do
not specify future narrow-intermediate overflow behavior.

## Questions for the contract

- How do the C99-like promotion and conversion rules map to arbitrary sized
  OpenQASM integers, integer literals, and unsized types? In particular, do
  not assume an expression's width is its destination width.
- Which signed arithmetic overflows should produce a checked failure, and at
  what intermediate width? Separate this choice from the existing documented
  two's-complement destination conversion.
- Which currently accepted narrow array-element expressions retain enough type
  information for correct promotion? Audit them before expanding arithmetic.
- How should division, remainder, zero divisors, and the minimum-value divided
  by `-1` behave for each supported intermediate width and skipped path?

No converter or backend behavior is changed by this assessment.
