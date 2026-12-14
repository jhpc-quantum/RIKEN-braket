# Sized signed array arithmetic: Stage 1 audit

This assessment supports #794. It records current converter behavior on a
host with 32-bit native INT; it does not change that behavior. The proposed
policy follows the existing signed scalar arithmetic contract and is a
converter choice, not a claim that OpenQASM specifies these exact promotions.

## Current acceptance and rejection

With `array[int[8],2] v={127,-128}; int i=0; int[8] a=1;`:

| Expression or statement | Current result |
| --- | --- |
| `int r=v[0]+1;` | Accepted. |
| `int r=v[i]+1;` | Accepted; runtime bounds assertions are emitted. |
| `int r=(v[i]+1)*2;` | Accepted. |
| `int[8] r=v[i]+1;` | Rejected as a sized scalar assignment from a sized signed array. |
| `int r=v[i]+a;` | Rejected as arithmetic on a non-native signed scalar. |
| `int r=v[i]/1;` | Accepted by an existing path, although division is outside #794's proposed subset. |
| `int r=v[2]+1;` | Rejected for an out-of-bounds static index, including inside `if(false)`. |
| `for int j in [1:0] { int r=v[i]+1; }` | Accepted without emitting a runtime bounds assertion for the empty loop. |

A mixed UINT operand was rejected in the probe. A native-width signed array
read in arithmetic assigned to a narrow scalar was accepted. These observations
describe the tested forms, not every possible consumer or expression.

## Execution probes

Using a non-MPI bra build, `v[-1]` in `(v[i]+1)*2` produced -254. A runtime
index of 2 produced an `ASSERT` failure when reached, while the same index in
a skipped branch did not execute the check. Adding 127 to native INT_MAX
through an array read produced the existing checked INT overflow error.
These probes do not establish correctness for every index or expression tree.

## Implementation paths and hazards

`__is_initial_signed_arithmetic` recognizes signed scalar operands but not
array reads. The binary-expression guards use
`__mentions_sized_signed_scalar`, which can therefore reject an expression
mixing an array read with a narrow scalar even though a read plus a literal
can be accepted. Separately, `__emit_sized_signed_scalar_assignment` rejects
expressions mentioning a narrow signed array unless they are a supported
direct read or cast of one. Loop-body validation has a corresponding guard.
These paths must use consistent eligibility rules; removing a guard wholesale
would also admit excluded operand types and operators.

`__direct_sized_signed_array_read_type` recognizes direct one-dimensional
scalar reads using declaration-captured width metadata. Actual index validation
and evaluation must still go through `__array_access`: it validates static
indices and captures runtime indices with bounds assertions and negative-index
normalization. Extending arithmetic should retain each reached read's checks,
temporary lifetime, and existing right-before-left binary evaluation order.
In particular, test repeated reads with different runtime indices and nested
expressions, without reusing or releasing an index temporary too early.

Existing array-read arithmetic outside the new subset, including division,
must not be described as newly supported or silently changed without an
explicit compatibility decision. Assignment to a sized signed array element
has its own conversion and restrictions and needs separate verification before
it is included. Compound array element targets and mixed signed/unsigned
arithmetic remain outside #794.

## Proposed focused follow-up

Extend the existing signed-only `+`, `-`, `*` expression subset to direct
sized signed array element reads alongside supported signed scalar operands,
literals, and nested expressions. Preserve native checked INT intermediates;
apply sized destination conversion after the completed expression. Validate
constant and runtime indices, width 1 and native width, self-referencing
assignments, reached versus skipped bounds and overflow errors, empty loops,
and excluded operators and types. Confirm static validation and emitted code
agree for normal, branch, and loop paths before changing implementation.
