# Native INT constant arithmetic boundary audit (#691)

Stage 1 characterizes the current converter and bra behavior. It does not
change semantics or select an overflow implementation. Run
`qasm2qcx_constant_int_boundaries_characterization.py --bra bra/bin/bra` on a
converter host and bra build with compatible native INT widths. The observations
below use a 32-bit INT and the available local bra executable.

## Observed behavior

| Case | Converter and bra outcome |
| --- | --- |
| Constant operand `INT_MAX + 1` | Converter emits `2147483648`; reached bra execution fails with a lexical-cast error. |
| Constant operand `INT_MIN - 1`, `INT_MAX * 2`, or `INT_MIN / -1` | Converter emits a native-INT-out-of-range result; reached bra execution fails with a lexical-cast error. |
| `const int R = INT_MAX + 1` followed by a use of `R` | Converter accepts it and emits an out-of-range literal for the later use; reached bra execution fails. |
| `(INT_MAX + 1) - 1` using a named constant | Converter folds the complete expression to `INT_MAX`, and bra prints that value; the overflowing intermediate is not diagnosed. |
| `INT_MAX - 1` and `INT_MIN + 1` | Accepted and executed with the expected in-range values. |
| `const int R = 1 / 0` | Converter reports `ZeroDivisorException`. |
| Runtime expression `int r = 1 / 0` | Converter emits a division; reached bra execution reports integer division by zero. |
| Variable operands for the four overflowing arithmetic cases above | Converter emits runtime arithmetic; reached bra execution reports `std::overflow_error`. |
| `if (false) { r = INT_MAX + 1; }`, with literals or a named constant | Converter accepts and emits an out-of-range literal inside the skipped instruction; bra completes and prints the unchanged destination. |
| `false && ((INT_MAX + 1) > 0)` with a named constant | Converter accepts the program, and bra completes with `false`. |
| Overflowing assignment inside an empty constant loop | Converter accepts it; bra completes with the unchanged destination. |

The `INT_MAX`/`INT_MIN` notation in the table denotes the actual numeric
endpoints substituted by the characterization script; it is not a claim that
these names are built-in OpenQASM identifiers. The constant-declaration example
uses a non-`const` destination after the declaration. A program that never uses
the out-of-range constant requires separate characterization.

The skipped examples are important: although an out-of-range folded literal
appears in an emitted instruction, the tested bra build does not evaluate that
operand on the skipped path. The earlier shorthand that bra rejects such a
literal "while parsing" is too broad. The observed failure is on a **reached**
instruction. This distinction is essential to preserving skipped execution.

## Implementation points and questions for Stage 2

- `visit_BinaryExpression` folds literal `+`, `-`, `*`, `/`, and `%` with
  Python arithmetic and sets an INT literal result without checking every
  intermediate against the native INT range. Existing UINT normalization and
  other value types must retain their current behavior.
- `__evaluate_constant` and expression context distinguish some static
  validation and constant evaluation paths. Division and remainder already
  have a runtime deferral path for zero divisors. Any fix must examine actual
  call paths and nested/short-circuit behavior, rather than assuming every pair
  of literal operands must be rejected during conversion.
- An invalid intermediate in a genuinely evaluated compile-time constant
  expression should be diagnosed at that intermediate, even if a later
  operation would bring the mathematical result back into range. The exact
  diagnostic type and the supported policy are decisions for Stage 2.
- An invalid literal-only operation occurring in a runtime expression needs a
  representation that preserves reached failure and skipped success. Consider
  lowering the operation to checked QCX arithmetic instead of folding it to an
  out-of-range literal. Do not resolve only the final literal while ignoring an
  invalid nested intermediate.
- Preserve valid `INT_MIN` literal construction, integer quotient truncation,
  divide-by-zero behavior, and the separate existing remainder policy for
  `INT_MIN % -1`. Native signed overflow checks do not settle non-native signed
  arithmetic or the pending promotion design.
- Characterize constant declarations, runtime declarations, nested operands,
  signed/unsigned and float type selection, temporaries, and converter state
  restoration before assuming a single check covers every path.
- Test reached and skipped `if`, short-circuit operands, empty loops, and
  constant declarations independently. Static validation should still reject
  invalid types and widths on skipped paths without evaluating runtime values.

## Reproduction and limits

```sh
python3 bra/test/qasm2qcx_constant_int_boundaries_characterization.py --bra bra/bin/bra
```

Omit `--bra` to report conversion acceptance or rejection only. This script
prints outcomes and is a characterization tool, not an assertion-based
regression test. It rejects MPI startup failures as invalid execution evidence.
Results reflect the tested executable and host; they do not establish all
possible constant contexts or other backend widths. OpenQASM does not prescribe
the converter's checked-native-overflow policy merely by invoking C99-like
promotion and conversion rules; see the [integer promotion design](qasm2qcx_integer_promotion_design.md).
