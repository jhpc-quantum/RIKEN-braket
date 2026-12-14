# Sized signed array-element arithmetic assignment: Stage 1 audit

This assessment supports #800. It records existing behavior and a proposed
scope; it does not change the converter. Native INT promotion and signed
narrowing refer to the existing documented converter policy.

## Observed behavior

With `array[int[8],2] v={127,-128}; int i=0; int j=1; int[8] a=1;`:

| Statement | Current result |
| --- | --- |
| `v[0]=v[1]+a;` | Rejected: sized signed assignment from a sized signed array. |
| `v[i]=v[j]+a;` and `v[i]=v[i]+a;` | Rejected with the same diagnostic. |
| `v[i]=a+1;` | Accepted, with runtime destination bounds checks. |
| `v[i]=v[j];` | Accepted, with separate destination and RHS bounds checks. |
| `if(false) {v[i]=v[j]+a;}` | Rejected. |
| `for int k in [1:0] {v[i]=v[j]+a;}` | Accepted without emitting the loop body. |
| `array[int[8],1] w={v[i]+a};` | Rejected. |

Probes with a narrow array read plus UINT, or divided by an integer, were
rejected in ordinary code but accepted inside an empty expanded loop. An
out-of-bounds static destination index was rejected both normally and in a
skipped `if` branch. These probes characterize the listed forms only.

## Implementation paths

The array-element assignment path captures and validates its destination via
`__array_access`, retaining a runtime index temporary until the enclosing
`finally` block. It calls `__emit_sized_signed_scalar_assignment` with direct
array reads enabled, but without `allow_array_arithmetic`. The corresponding
sized scalar destination path already enables that option. The helper evaluates
the complete RHS, converts it to the declared signed width, and then emits the
store through the supplied target. It releases temporaries allocated during
the RHS while the caller retains ownership of the destination index.

The helper's direct-read option also accepts certain explicit casts. Preserve
that pre-existing behavior. Enabling arithmetic for the array-element call
must use the existing signed-only classifier rather than admitting all array
expressions. The separate array initializer path calls the helper as well;
it can remain unchanged for #800 and should have a regression test.

Loop-body validation currently checks the inferred RHS type for sized signed
array element assignments but does not apply the narrow-array expression guard
used by normal emission. That explains why some rejected expressions are
accepted in empty expanded loops. Stage 2 should make the static eligibility
check consistent for the affected assignment forms, including skipped paths,
while preserving previously supported direct reads and casts. This is an
intentional tightening of empty-loop validation, not a change to runtime
evaluation. Characterize static index validation separately: empty loop bodies
do not necessarily evaluate or bounds-check constant indices.

## Proposed implementation and checks

- Permit direct reads from sized signed arrays within the existing signed-only
  binary `+`, `-`, and `*` expression subset for ordinary sized signed array
  element assignment. Keep other operators, mixed unsigned operands, and
  unsupported casts restricted where they were restricted before.
- Capture and validate the destination index once, evaluate the RHS using the
  established right-before-left binary order, apply checked native INT
  arithmetic, convert to the destination element width, and write last.
- Test static and runtime, positive and negative, aliased and distinct indices;
  mixed signed widths; nesting; narrowing; overflow; reached and skipped bounds
  failures; and cleanup after conversion errors. Verify the captured destination
  index is not reused by RHS temporaries and remains live until the final store.
- Cover ordinary, skipped-branch, runtime-loop, expanded-loop, and empty-loop
  validation. Preserve direct read/cast behavior and the separate array
  initializer restriction. Execute representative generated QCX with bra.
