# Sized signed unary negation: initial converter policy

This policy supports #810 and extends the existing signed arithmetic contract.
It is a converter mapping, not a claim that OpenQASM mandates this exact
promotion or overflow behavior for every width. Specification evidence and
current behavior are recorded in `qasm2qcx_sized_signed_negation_audit.md`.

## Supported subset

Permit unary `-` on supported sized and unsized signed scalar values, signed
integer literals, direct reads from one-dimensional sized signed arrays, and
recursively supported signed-only arithmetic expressions, including nested
negations. The resulting expression can appear where the existing signed-only
arithmetic subset is supported, including supported ordinary assignments and
compound-assignment right-hand sides.

This extension does not add mixed signed/unsigned expressions, explicit
casts as otherwise excluded expression operands, array-element compound
operators beyond those already supported, or iterator values as arithmetic
operands. Preserve independent UINT, FLOAT, COMPLEX, and angle unary behavior
and the existing restrictions on array initializer expressions. Supported
array reads must retain their existing index checks and lifetime rules.

## Promotion, negation, and destination conversion

Promote each supported signed operand to native QCX INT for negation, as in
the existing signed-only binary arithmetic policy. An evaluated native INT_MIN
operand cannot be negated in the native INT domain: a constant context reports
the existing converter error and a reached runtime operation fails its
existing check. No target write occurs after a failed operand or negation.

Apply a sized scalar or array-element destination's existing conversion only
after the complete expression has succeeded. For a native width greater than
8, `int[8] a=-128; int r=-a; int[8] n=-a;` produces native intermediate
128, stores 128 in `r`, and stores -128 in `n` after conversion. This is
not a claim that signed unary arithmetic wraps at the operand width.

The syntax for the native INT_MIN literal must stay accepted: its sign is a
unary AST operator applied to the positive magnitude, but the literal spelling
is not the same operation as negating a stored INT_MIN. A second negation of
that minimum value remains subject to the native overflow rule. Preserve
existing rejection of operands outside the native domain.

## Evaluation and validation

Preserve ordinary left-first binary expression evaluation and the existing
operand evaluation within unary negation. Reached runtime bounds and overflow
checks execute normally; skipped runtime branches and short-circuited operands
do not execute them. Static name and type validation remains active in skipped
paths and empty loops, subject to existing index-validation behavior. Constant
and runtime evaluations agree on values and whether an evaluated operation
fails, though their diagnostics may differ.

## Test boundaries

Cover widths 1, 8, and native width; positive, negative, and zero values;
constant and runtime values; nested unary and binary expressions; and scalar
and array-element destinations. Include static and runtime array reads,
negative and invalid indices, self-reference, mixed signed widths, INT_MIN
literal versus value negation, skipped paths, checked overflow before target
write, and temporary cleanup after converter errors. Verify unsupported types
and excluded forms stay rejected in ordinary and skipped paths.
