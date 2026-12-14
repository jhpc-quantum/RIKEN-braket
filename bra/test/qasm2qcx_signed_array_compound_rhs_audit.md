# Signed array reads in scalar compound arithmetic: Stage 1 audit

This assessment supports #796 and records current converter behavior without
modifying it. It applies the existing converter policy for checked native INT
arithmetic and signed destination conversion; it does not claim that OpenQASM
mandates that exact promotion policy.

## Observed behavior

For `array[int[8],2] v={127,-128}; int i=0; int[8] a=1;`, the
converter currently rejects `a+=v[i]` and `a*=v[i]+a`. It also rejects
`a-=v[i]` in `if(false)` and `a+=v[i]` in an empty constant loop. The
rejection is `compound assignment to sized signed scalar` in these probes.
With a 32-bit native INT, a separate `int[32] x=1; x+=v[i];` probe is already
accepted and emits two runtime index assertions before the native assignment.
Native-width compound behavior is outside the change and must be preserved.

## Relevant implementation paths

`__is_initial_signed_arithmetic` already accepts direct one-dimensional sized
signed array reads when called with `allow_array_reads=True`. Its default is
false. Both the loop-body compound-assignment validator and the narrow scalar
compound-emission path currently use the default, accounting for the observed
rejections. Enabling the option in both places is a candidate implementation;
it must retain the existing operator and signed operand restrictions and pass
the iterator context during loop validation.

The normal compound path allocates a native INT temporary, emits a snapshot of
the target, evaluates the RHS, applies the checked compound operation to the
snapshot, converts the result to the destination width, and writes the target.
The snapshot remains in `__used_temporary_variables` until the enclosing
`finally` block, so the allocator should not reuse it for array index or RHS
temporaries. A separate probe of `a+=a+1` shows the snapshot before the RHS
operation and the target write after conversion.

The ordinary array-read path evaluates runtime indices through
`__array_access` and `__capture_array_index`, emits lower and upper bound
assertions, and normalizes negative indices. A separate `int[8] r=v[i]+a`
probe shows those assertions before the read. No combined snapshot and
array-read instruction sequence is emitted yet because the feature is
currently rejected; verify the combined ordering and temporary ownership after
enabling it, especially with multiple runtime-indexed reads.

RHS binary arithmetic keeps the converter's existing right-before-left
evaluation order. Static validation must remain active in skipped paths and
empty loops, while runtime bounds and overflow checks run only when reached.
The precise treatment of a statically invalid array index in an empty loop
should be characterized against existing behavior rather than assumed.

## Stage 2 and test boundaries

- Admit direct sized signed array reads, including reads inside supported
  nested signed-only `+`, `-`, and `*` expressions, on the RHS of narrow
  signed scalar `+=`, `-=`, and `*=`.
- Check emitted snapshot, index capture, bounds checks, arithmetic,
  conversion, and final write order. Exercise self-reference and multiple reads.
- Preserve rejection of array-element targets, UINT or other unsupported RHS
  operands, explicit casts, unsupported operators, and active iterator values
  as arithmetic operands. Validate index expressions through existing paths.
- Cover widths 1, 8, and native width; constant and runtime indices including
  negative and out-of-bounds values; overflow; skipped paths; and empty loops.
  Compare bra numerical results and verify that errors occur before target
  writes in generated QCX.
- Preserve native-width behavior and test temporary cleanup on rejected input.
