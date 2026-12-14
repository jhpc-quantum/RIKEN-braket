# Sized signed division and remainder: Stage 1 audit

This assessment supports #802. It records the specification evidence and
existing converter and bra behavior; it does not change implementation.

## Specification evidence and remaining ambiguity

The [OpenQASM 3.0 classical instructions](https://openqasm.com/versions/3.0/language/classical.html#integers)
and [3.1 classical instructions](https://openqasm.com/versions/3.1/language/classical.html#integers)
list integer `/` as integer division and `%` as modulo, and give positive
examples. The [3.0 types and casting page](https://openqasm.com/versions/3.0/language/types.html)
describes the built-in `mod` as the remainder from integer division. These
passages do not explicitly specify the rounding direction or remainder sign
for negative integer operands. The C99 reference on the classical page near
the complex-number section applies to complex operations; it should not be
used alone as proof of the signed integer `/` and `%` rules. Similarly, the
documented C-like integer promotion discussion does not fully define arbitrary
OpenQASM widths. Further authoritative evidence or clarification is needed
before asserting that a particular negative-operand policy is mandated.

The existing converter policy uses truncation toward zero and a remainder with
the dividend's sign. This is a proposed continuation of current behavior,
not a conclusion that the specification passages above mandate it. The
[evaluation-order section](https://openqasm.com/versions/3.0/language/classical.html#evaluation-order)
states left-to-right evaluation, while the existing converter's ordinary
binary arithmetic evaluates the right operand first. The initial signed
arithmetic contract explicitly recorded this discrepancy; extending division
and remainder must not silently describe the existing order as conforming.

## Current behavior probes

On the 32-bit native INT test host, `int[8] a=-7; int r=a/3;` and the
corresponding `%` expression are rejected as arithmetic on a non-native signed
scalar. `array[int[8],1] a={-7}; int r=a[0]/3;` is already accepted through a
separate path. As with earlier array arithmetic, existing accepted behavior
must be characterized rather than attributed to the new feature.

For unsized constant operands, `-7/3` folds to -2 and `-7%3` folds to -1.
Constant `INT_MIN/-1` raises `InvalidIntegerArithmeticException`, constant
`INT_MIN%-1` yields 0, and constant division by zero raises
`ZeroDivisorException`. These are converter diagnostics and policy, not a
claim about a specification-mandated diagnostic.

Bra numerical probes for unsized runtime operands gave the following results:

| Dividend | Divisor | Quotient | Remainder |
| --- | --- | --- | --- |
| -7 | 3 | -2 | -1 |
| 7 | -3 | -2 | 1 |
| -7 | -3 | 2 | -1 |
| 7 | 3 | 2 | 1 |

Reached runtime division and remainder by zero produced their respective
integer zero-divisor errors. Runtime `INT_MIN/-1` produced an integer division
overflow error; runtime `INT_MIN%-1` returned zero. In `bra/src/state.cpp`,
the signed remainder path avoids the C++ undefined operation for divisor -1.
These probes do not establish behavior for every expression or destination.

## Implementation considerations for the next stage

- Extend the signed-only arithmetic classifier carefully so `/` and `%` work
  in supported nested expressions with signed scalar and direct sized signed
  array operands. Ensure scalar, array-element, ordinary, loop, and skipped-path
  validation use the same subset. Keep unsigned operands and explicit casts
  outside it unless separately designed.
- Preserve checked native INT intermediates and apply destination narrowing
  only after the complete expression, as for the existing signed `+`, `-`,
  and `*` policy. Explicitly check constant and runtime zero and overflow
  paths, including `INT_MIN%-1` and nested operands.
- A classifier shared with compound `+=`, `-=`, and `*=` also governs their
  RHS. Decide explicitly whether enabling `/` and `%` there is in scope;
  keep `/=` and `%=` themselves excluded from the narrow signed extension.
- Preserve previously accepted native-width and array-read cases unless a
  separate compatibility change is justified. Check emitted error ordering,
  skipped branches, short-circuit operands, empty loops, array bounds, and
  cleanup of temporaries. The existing right-before-left order remains a
  documented limitation requiring separate resolution if strict conformance
  is required.
