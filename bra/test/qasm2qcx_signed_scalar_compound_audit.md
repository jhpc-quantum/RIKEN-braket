# Sized signed scalar compound arithmetic: implementation audit

This Stage 1 assessment supports #792. It extends the converter policy in
`qasm2qcx_signed_arithmetic_contract.md`; it does not change converter behavior
or claim that OpenQASM mandates this particular width promotion policy.

## Current behavior

The normal assignment path, `__emit_classical_value_assignment`, rejects all
compound operators for non-native-width sized signed scalars. Explicitly sized
native-width scalars instead use the existing native assignment path. A probe
of `int[32] a=127; a+=1;` on a 32-bit host emits `LET A1 += 1`. The existing
native-width behavior must not be unintentionally restricted by this issue.

The loop-body validation path independently rejects narrow signed scalar
compound assignments, including in empty loops. A skipped `if` body is also
validated and currently rejects them. Both validation and normal emission must
agree on the newly supported forms without weakening validation in skipped
paths. Sized signed array element targets have separate rejection guards and
remain out of scope. Sized signed scalar compound operations with UINT operands
are also rejected; mixed signed/unsigned support remains out of scope.

The existing `__is_initial_signed_arithmetic` recognizes the signed scalar
expression subset from #790, including nested `+`, `-`, `*`, signed scalar
identifiers, and integer literals. It excludes array reads, explicit casts,
UINT values, and active iterators. Validation of a compound RHS must use the
same supported subset and iterator context rather than only checking its final
inferred type; otherwise an excluded nested operand could be accepted.

## Proposed semantics for the new subset

For a mutable sized signed scalar target and `+=`, `-=`, or `*=`, capture the
target's value and evaluate the supported RHS without writing the target.
Compute the operation in a native QCX INT temporary with the existing checked
arithmetic. Then apply the existing sized signed conversion and write the
target. For example, `int[8] a=127; a+=1;` computes 128 in native INT and
stores -128. `a += a*2` uses the original value of `a` for both reads.

The existing binary arithmetic lowering evaluates the right operand before
the left. This proposal preserves that behavior within RHS expressions; the
target snapshot and final write must not accidentally alter it. The converter
does not currently claim general OpenQASM left-to-right expression evaluation.
If an executed RHS or operation fails, the final target write is not reached.
Skipped runtime operations do not run; static errors are still diagnosed in
skipped branches and empty loops.

`__emit_sized_signed_scalar_assignment` already evaluates an expression,
performs signed conversion, writes last, and releases its temporaries. Reusing
it with a synthetic binary expression is a possible implementation, but its
right-before-left evaluation does not itself capture the target before the
RHS. An explicit snapshot, or evidence that the chosen representation has
equivalent behavior for every admitted RHS, is needed. Ensure temporary
cleanup on conversion errors and avoid stale metadata for synthetic ASTs.

## Test boundaries

- Exercise widths 1, 8, and native width; mixed signed widths; literal,
  constant, nested, and self-referencing RHS values; and all three operators.
- Verify destination narrowing only after the checked native operation, plus
  reached overflow, skipped execution, and target-write ordering.
- Exercise ordinary blocks, runtime and expanded loops, empty loops, local
  shadowing, and iterator restrictions with consistent static validation.
- Preserve the existing native-width cases and rejection of narrow UINT,
  array, cast, other operator, and unsupported nested RHS forms. Cover sized
  signed array targets and constant targets separately.
- Run converter unit tests and execute representative generated QCX with bra.
