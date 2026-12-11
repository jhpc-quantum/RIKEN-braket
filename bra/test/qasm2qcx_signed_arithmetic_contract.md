# Initial signed-arithmetic contract

This contract supports issue #788. The initial policy was agreed during the
design discussion; it does not describe a new implemented feature. The [behavior audit](qasm2qcx_signed_arithmetic_behavior_audit.md)
records current acceptance and rejection, and the earlier
[signed-width audit](qasm2qcx_signed_width_audit.md) records the specification
evidence. OpenQASM describes C99-like integer conversion ranks but does not
provide a complete promotion table for arbitrary OpenQASM widths and unsized
types. The mapping below is a **proposed converter contract**, not a claim that
the specification mandates this exact mapping.

## Initial expression subset

Let `W` be the native QCX INT width. Consider binary `+`, `-`, and `*` where
each operand is a supported scalar signed integer value, an integer literal,
or a recursively supported expression of this subset. This first subset
includes sized `int[n]` values with `1 <= n <= W`, unsized `int` values, and
signed integer constants. It excludes array-element reads, UINT and other
types, loop iterators whose signed-width metadata cannot be preserved, and
operands or results outside the native QCX INT domain. An explicit cast is not
implicitly a license to bypass excluded expression checks.

For the initial subset, promote each signed operand to a **native INT
intermediate** before applying a binary operator. This is a proposed mapping
consistent with the intuition behind C integer promotion for narrower signed
values; the correspondence for arbitrary OpenQASM widths must not be assumed
without further specification work. The result of each operation is a native
signed intermediate, not the destination's `int[n]` width. Explicitly sized
`int[W]` and unsized `int` remain distinct for existing cast rules even though
this subset uses the same native storage and arithmetic domain for them.

Evaluate operands in the converter's established order and check each reached
intermediate against the native INT range. Constant evaluation reports a
converter error for an evaluated out-of-range result; runtime evaluation uses
bra's checked INT instructions and reports an overflow if reached. A skipped
branch or short-circuited operand must not perform runtime arithmetic, while
names and static types remain validated. Computing the entire RHS and all
checks precedes the destination write.

## Destination conversion

Only after evaluating the complete expression, convert an ordinary assignment
or initializer to its destination type using the existing documented policy.
For `int[n]`, retain the low `n` bits and interpret them as two's complement;
unsized INT retains its existing native behavior. This is a conversion policy,
not a statement that signed arithmetic wraps at width `n`.

Assuming `W=32`, the intended outcomes for the proposed subset include:

| Example | Proposed result |
| --- | --- |
| `int[8] a=127; int r=a+a;` | Native intermediate and `r` are `254`. |
| `int[8] a=127; int[8] r=a+a;` | Intermediate is `254`; destination conversion stores `-2`. |
| `int[8] a=-128; int[16] b=1; int r=a-b;` | Native intermediate and `r` are `-129`. |
| `int[8] a=127; int r=(a+a)*2;` | Each reached intermediate is native INT; `r` is `508`. |
| `int[31] a=1073741823; int r=(a+a)+2;` | The final native INT addition overflows and fails if reached. |

These examples assume supported initialization and scalar reads. Static type
and width errors must still be diagnosed in skipped or empty paths.

## Deferred operations and decisions

Do not silently extend this initial contract to compound assignment, unary
negation, bitwise operations, shifts, exponentiation, comparisons, arrays,
mixed signed/unsigned arithmetic, or wider-than-native values. Each needs a
specified promotion rule and tests; compound assignment additionally needs an
explicit decision on target capture, operation type, and conversion back to
the target. Existing behavior for these forms is unchanged by this proposal.

Division and remainder are also deferred from the first implementation. For
native INT operations, retain the existing checked policy: a reached zero
divisor fails, `INT_MIN / -1` fails, and `INT_MIN % -1` yields zero. Constant
and runtime paths must agree on values and on whether a reached operation
fails; their error mechanisms may differ. A later extension must define operand
promotion and any narrower intermediate before applying these rules. The
OpenQASM text reviewed so far does not establish that arbitrary-width signed
arithmetic wraps; this proposal does not assume it does.

Narrow signed array-element arithmetic is an explicit follow-up audit: some
forms currently lower to native INT without preserving the same scalar width
checks. The proposed initial scalar implementation must not silently broaden
those paths or claim they have been validated.

## Review and acceptance questions

1. Is native INT promotion an acceptable initial **converter policy** for
   signed-only `+`, `-`, and `*`, given the specification's C99-like wording?
2. Should reached native signed overflow continue to fail consistently in
   constant and runtime evaluation, as existing QCX INT arithmetic does?
3. Should compound assignment and array-element reads remain excluded until
   their target conversion and promotion behavior are reviewed separately?

Only after these choices are agreed should a separate implementation issue
define tests and lowering. Boundary cases should include `int[1]`, `int[W]`,
mixed signed widths, literals, nested expressions, constant/runtime parity,
out-of-range intermediates, skipped paths, and preservation of destinations on
failure.
