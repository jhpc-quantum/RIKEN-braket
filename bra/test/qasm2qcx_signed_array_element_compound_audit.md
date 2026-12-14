# Sized signed array-element compound arithmetic: Stage 1 audit

This assessment supports #798. It records current converter behavior and a
proposed implementation; it does not change converter behavior. Native INT
promotion and sized destination conversion follow the existing converter
policy and are not asserted to be mandatory OpenQASM promotion rules.

## Current behavior and validation

For `array[int[8],2] v={127,-128}; int i=0;`, probes of `v[0]+=1`,
`v[i]+=1`, the latter inside `if(false)`, and the latter in an empty expanded
loop all fail with `compound assignment to sized signed array element`. A
native-width `int[32]` array element also fails on the 32-bit test host.

There are independent guards in `visit_ClassicalAssignment` and the loop-body
validator. The latter also validates the RHS type and array assignment
operator; simply deleting either guard could broaden unsupported operators or
mixed-type behavior. Validate the new RHS structurally using the existing
signed arithmetic classifier with `allow_array_reads=True`, and keep array
element `+=`, `-=`, `*=` as the only newly admitted operators. Pass the loop
iterator context for skipped and empty paths. Verify whether type and static
index errors in empty loops follow existing validation behavior rather than
assuming all out-of-bounds constants are rejected there.

## Destination capture and lifetime

After the normal array guard, `__array_access` validates a static destination
index or captures a runtime index, emits bounds checks and normalizes negative
indices. The caller retains the captured index temporary until its `finally`
block. The `previous_temporaries` snapshot is taken after destination capture;
RHS error cleanup must not release that index or any enclosing temporary.

For an ordinary `v[i]=v[i]` probe, the converter emitted separate destination
and RHS index captures and bounds checks; the final store used the destination
index temporary. A UINT array `u[i]+=u[i]` probe additionally showed a target
value snapshot before evaluating the RHS and a final store through the original
destination index. `__emit_uint_array_compound_assignment` is a useful
reference, though its unsigned conversions and masking are not the signed
policy. No signed compound sequence exists yet because it is rejected.

## Proposed lowering

For an eligible sized signed array element:

1. Capture and bounds-check the destination index once using the existing
   array path, retaining it until the final store or failure cleanup.
2. Snapshot the original signed element into a separate native INT temporary.
3. Evaluate the signed-only RHS using the existing right-before-left binary
   expression behavior, with normal checks for any array reads.
4. Apply the checked native INT operation to the snapshot, convert the
   completed result to the element's declared width, and store through the
   captured destination index. No target write should precede the checks.

The existing sized signed scalar compound lowering implements the snapshot,
operation, and conversion policy. Consider extracting a shared helper that
accepts an already captured target; it must preserve index ownership and
avoid routing native-width array elements through an incompatible generic
path. Keep array slices, mixed signed/unsigned operands, unsupported casts and
operators, and iterator values outside the agreed arithmetic subset.

## Validation targets

Test widths 1, 8, and native width; static, runtime, negative, and invalid
indices; all three operators; mixed signed widths; nested and multiple reads;
aliasing such as `v[i]+=v[i]` and `v[i]+=v[j]`; and RHS expressions that use
the target's index variable. Check index capture occurs once for the
destination, target snapshot precedes RHS evaluation, and the write follows
all checks. Exercise reached and skipped bounds failures and native overflow,
expanded and runtime loops, and temporary cleanup on conversion errors.
Execute representative generated QCX with bra and compare narrowing results.
