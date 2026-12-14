# Comparison evaluation order: follow-up assessment for #806

This assessment follows the ordinary arithmetic change on this branch. It
records current comparison behavior and does not modify the converter. See
`qasm2qcx_expression_evaluation_order_audit.md` for the OpenQASM 3.0 and 3.1
specification wording and the distinction between operand order and operator
associativity.

## Scalar comparison probes

With `array[int,1] v={1}; int i=2; int z=0;`, a reached `1/z` fails
with division by zero and `v[i]` fails a runtime bounds assertion. Bra probes
on the current branch produced:

| Context | First failure |
| --- | --- |
| `bool x=(1/z)<v[i];` | Right-hand array bounds. |
| `bool x=v[i]<(1/z);` | Right-hand division by zero. |
| `if((1/z)<v[i]) {}` | Right-hand array bounds. |
| `while((1/z)<v[i]) {break;}` | Right-hand array bounds. |

This confirms the issue is not limited to Boolean value initialization.
The ordinary arithmetic operands in these examples already use the newly
left-first arithmetic path; the outer comparison still visits its RHS first.

## Code paths and ownership

`__emit_comparison_condition` first dispatches register comparisons and
specialized angle comparisons. For the remaining scalar path it calls
`__condition_operand` on `condition.rhs`, then `condition.lhs`, resolves
comparison types, and materializes conversions. `__emit_condition` snapshots
the used-temporary set and releases newly acquired temporaries if an error
escapes. On success, the comparison helper releases operand and conversion
temporaries after emitting `JUMPIF` and its alternate jump.

Runtime indexed array reads returned by `__condition_operand` are materialized
in owned temporaries after their captured index checks. Static array elements
and scalar identifiers can be returned as deferred LVALUEs. Simply swapping
the two calls should preserve acquired operand temporaries, but must be tested
with nested RHS expressions, indices, type conversions, a failure in the
second operand, and a surrounding short-circuit. Type-dependent conversions
currently occur after both operands have been evaluated; check whether their
runtime failures introduce a distinct ordering issue before claiming that all
scalar comparison evaluation is fully resolved.

The inspected specialized angle comparison path snapshots left before right.
The runtime register comparison path enters the left expression context
before the right; the inspected static ordered/equality register paths also
enter left before right. These are code observations, not exhaustive proofs
for every nested angle or register operand. They should be covered by separate
probes before changing or declaring them fully conformant.

## Proposed next implementation

Change the ordinary scalar comparison operand calls to left then right while
preserving semantic operand positions and cleanup. Add numerical tests with
competing failures in both orders for Boolean values, `if`, and `while`, plus
successful noncommutative comparisons, nested arithmetic, array reads,
short-circuit paths, and a RHS conversion error after a live LHS temporary.
Probe mixed INT/UINT comparisons whose operand conversions may fail before
deciding whether the simple swap is sufficient. Preserve the separate angle
and register paths unless evidence shows they require a change. Update the
documentation only after the actual supported scope is verified.
