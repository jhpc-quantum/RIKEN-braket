# Expression evaluation order: Stage 1 audit

This assessment supports #806. It records specification text and selected
implementation probes; it does not change converter behavior. The examples use
a non-MPI bra build and the current converter on a 32-bit native INT host.

## Specification evidence

[OpenQASM 3.0](https://openqasm.com/versions/3.0/language/classical.html#evaluation-order)
explicitly states that expressions are evaluated from left to right, while
also providing an operator precedence table. [OpenQASM 3.1](https://openqasm.com/versions/3.1/language/classical.html#evaluation-order)
instead describes natural mathematical order using precedence and
associativity, including right-associative exponentiation. Its wording does
not repeat 3.0's explicit general statement about operand evaluation order.
Associativity and operand execution order are distinct: grouping `a**b**c`
as `a**(b**c)` does not by itself establish which potentially failing operand
is executed first. We should not claim the 3.1 page explicitly mandates the
same general execution order without further clarification.

## Runtime probes

Given `array[int,1] v={1}; int i=2; int z=0;`, compare the reached failures
involving `(1/z)` and `v[i]`. Here `v[i]` fails a bounds assertion.

| Expression | Observed first result |
| --- | --- |
| `(1/z)+v[i]` | Bounds assertion; the right operand executes first. |
| `(1/z)<v[i]` | Bounds assertion; the right comparison operand executes first. |
| `(1/z)**v[i]` | Division by zero in the left operand. |
| `(1/z)&v[i]` | Division by zero in the left operand. |
| `(1/z)<<v[i]` | Division by zero in the left operand. |
| `mod(1/z,v[i])` | Division by zero in the first function argument. |
| `false && ((1/z)+v[i]>0)` | Succeeds with false; the RHS is skipped. |

These are representative probes, not proof for every overloaded expression,
register selection, angle operation, or function. Comparison is independently
affected: `__emit_comparison_condition` calls `__condition_operand` on the
right before the left. Specialized register and angle comparison paths need
their own assessment. Array indices are evaluated through the usual array
access path, but their placement relative to another operand depends on the
containing expression: a `v[1/z]+v[i]` probe emitted the right array bounds
checks before the division used in the left index.

## Constant evaluation and implementation paths

`const int A=(1/0)+(2%0);` reports the right-hand `%` zero-divisor error
first. Ordinary binary arithmetic in `__visit_binary_expression` visits the
RHS first in both runtime and constant arithmetic paths. The same helper
handles `+`, `-`, `*`, `/`, and `%` after dispatching specialized angle,
power, shift, bitwise, and Boolean expressions.

The tested scalar bitwise, power, and shift paths evaluate operands in source
order; the bitwise and power helpers explicitly keep acquired operands live.
The tested runtime mathematical function path iterates over arguments in
source order and retains their storage. Logical `&&` and `||` emit a branch
after the left condition before executing the right. These findings are
limited to the inspected paths and probes; they do not establish the behavior
of every specialized path or constant validation route.

## Proposed focused follow-up

Start with ordinary binary arithmetic. Evaluate the left operand before the
right while retaining its temporary and any captured indexed value until the
result has been emitted. Preserve noncommutative operand positions, checked
arithmetic and conversion, constant-versus-runtime error behavior, and
exception cleanup. Test a later RHS failure after a left temporary has been
acquired, nested expressions, array reads, zero divisors, overflow, and
skipped logical RHS paths. The existing comparison path also needs correction;
it should be separately assessed for temporary ownership and specialized
angle/register cases before deciding whether to include it in the same fix.
Update documentation only for paths actually corrected.
