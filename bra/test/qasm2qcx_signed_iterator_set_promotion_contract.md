# Proposed policy: signed iterator set elements

This decision table supports #824. It is a proposed converter policy, not a
claim that the OpenQASM specification mandates every restriction or extension.
The Stage 1 audit records the relevant specification language and uncertainty.

The table applies to an explicitly sized `int[n]` iterator narrower than native
QCX INT. Existing native-width and unsized iterator behavior is outside this
change. Static type checks occur even in skipped branches and empty loops.
After a source is admitted, existing constant or reached-runtime value checks
still require its value to fit the iterator. Values are never silently wrapped
by the implicit set conversion.

| Set element form | Proposed policy | Reason |
| --- | --- | --- |
| Integer literal, including a directly negated literal | Accept if representable | Preserve established literal use; static value check applies. |
| Unsized signed identifier or direct array read | Accept subject to reached-value checks | Preserve existing target-defined INT usage as a documented compatibility subset; this is not a claim of lossless type promotion. |
| Explicitly sized signed identifier, direct array read, or `int[m](...)` cast | Accept if `m <= n`; reject if `m > n` | Every `int[m]` value then fits `int[n]`. An explicit `int[n](...)` performs its own conversion first. |
| Explicitly sized UINT result | Accept if its resolved width is less than `n`; otherwise reject | The whole unsigned range must fit the signed target. Existing UINT result-width analysis remains authoritative. |
| Unsized UINT result | Reject | Its native range is not losslessly representable in a narrow signed iterator. |
| Supported unary/binary signed arithmetic with a nonliteral operand | Reject for a narrow iterator unless wrapped in `int[n](...)` or another supported sized signed cast no wider than `n` | The converter uses native INT arithmetic intermediates; do not infer a narrow source type from fitting values or leaf widths. |
| Pure integer-literal signed arithmetic | Accept only after existing constant evaluation and representability checks | Preserve useful compile-time constants, without treating arbitrary runtime expressions as narrow. |
| Other operand types or unclassified expressions | Reject | Existing integer-set and expression validation remains in force. |

For example, `int[16] wide=1; ... in {wide+0}` would be rejected for an
`int[8]` iterator, even though the current value fits. `... in
{int[8](wide+0)}` would use the explicit signed cast and be accepted if the
inner expression is otherwise supported. A direct unsized `int` identifier
remains a deliberate compatibility case; its value is checked when reached.

Pure literal arithmetic must be recognized structurally, not by consulting
runtime state, and must use the existing constant-evaluation error policy.
Named constants are not automatically treated as literals: their declared
types remain meaningful. Nested expressions and casts must be validated by
their result forms without bypassing existing operator, width, or name checks.

The implementation should preserve source-order set capture, iterator
shadowing, and rejection in empty outer loops. It should not change UINT-only
or ordinary signed arithmetic promotion outside this set-iterator context.
Tests must distinguish type rejection from reached-only range failures and
cover constant/runtime sets, width one and native boundaries, unary/binary
expressions, casts, array reads, and skipped paths.
