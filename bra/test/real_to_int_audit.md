# REAL-to-INT conversion audit

Stage 1 of [#677](https://github.com/jhpc-quantum/RIKEN-braket/issues/677). This document characterizes the current implementation and identifies the paths to be changed; it does not execute an invalid floating-to-integer conversion or implement the fix.

## General operand path

`state::to_int` in `bra/src/state.cpp` handles `:INT:operand` in several branches:

| Operand | Current evaluation before conversion |
| --- | --- |
| Numeric literal, e.g. `:INT:3.9` | Parse as `real_type` with `boost::lexical_cast`, then cast to `int_type`. |
| REAL symbol, e.g. `:INT::PI`, `:INT::REAL:3.9` | `to_real`, then cast to `int_type`. |
| REAL variable or indexed element, e.g. `:INT:R:I` | `to_real`, then cast to native `int`. |
| COMPLEX symbol or variable, e.g. `:INT::I`, `:INT:Z:I` | `to_complex`, extract the real component, then cast to native `int`. |
| INT operand | Read as an integer; no floating conversion is needed. |
| UINT operand | Use the existing checked UINT-to-INT conversion. |

The REAL and COMPLEX branches listed above perform `static_cast` without first checking finiteness or the truncated result's range. An out-of-range floating-to-integer C++ conversion has undefined behavior ([C++ floating-integral conversions](https://eel.is/c++draft/conv.fpint)). Calls using `to_int` include ordinary `LET`, comparisons, printing, shift counts, and nested operand indices; the exact accepted syntax and index validation vary by instruction. The fix must not accidentally alter integer or UINT conversion semantics.

One existing parsing difference deserves care: in the general path `:INT:123` is parsed through `real_type`, while `read_apply_operand` parses that spelling as an INT literal. Float precision and lexical parsing can therefore affect large literal behavior independently of the range check. Stage 2 should preserve the established parsing behavior unless a separately justified change is tested; representability checks apply to the resulting `real_type` value. A lexical failure before a floating value is produced is a separate error from the proposed `std::out_of_range` conversion failure.

## Checked APPLY and remainder path

`state::read_apply_operand` in `bra/src/state_apply.cpp` resolves nested typed operands and indices, then `cast_scalar` handles REAL or COMPLEX-to-INT conversions. It uses `boost::math::isfinite`, `std::trunc`, and the interval `[-2**digits, 2**digits)` before the C++ cast; failures throw `std::out_of_range` with `REAL to INT conversion out of range`. COMPLEX conversion uses the real component. `APPLY` uses this reader, and integer `%=` uses it for both destination resolution and the RHS. Existing tests include nonfinite or out-of-range operands and preservation of the destination for these checked paths.

The general path and this checked path should share a conversion policy without losing their existing parsing, type, bounds-checking, and operand-resolution differences. In particular, replacing all operand resolution with the APPLY reader would require a broader compatibility audit.

## Boundary and execution requirements

- Check finiteness before attempting the C++ integer cast. After truncation toward zero, accept the native minimum and maximum representable results; reject results below the minimum or above the maximum. The interval expressed as the exact powers of two `[-2**digits, 2**digits)` avoids a rounded floating representation of `INT_MAX`, subject to the project's supported numeric types and two's-complement assumptions.
- Check the **truncated** value: for example, a finite value slightly below the minimum may still truncate to the minimum if the configured `real_type` can represent it. Values near the positive endpoint also depend on floating precision. Tests must construct actual representable neighbors, rather than assume all decimal fractions are distinct at that magnitude.
- Cover both signs, signed zero, native endpoints, just-inside and just-outside representable boundaries, NaN, infinities, REAL and COMPLEX real components, literals, variables, symbols, and indexed/nested operands. Check the imaginary-component policy separately: conversion to INT uses the real component.
- A failed RHS conversion must precede the destination write. A skipped instruction must not evaluate its operand. Test direct state calls as well as the CLI where feasible; a CLI process failure alone cannot prove the destination remains unchanged.
- `bra`'s release build uses `-Ofast`; validate finite classification and endpoint behavior under that configuration, as well as any relevant configured `real_type` variants. Do not assume ordinary `std::isfinite` checks survive aggressive floating-point optimization.

## Stage 1 characterization

`bra/test/real_to_int_numerical.py` exercises only safe, in-range values through ordinary `LET`, a literal, `:PI`, an indexed REAL, a COMPLEX variable's real component, integer remainder, and an `APPLY` operand. It also places an out-of-range conversion behind an unconditional jump, so the conversion is not executed. The local release `bra` produced the expected truncation-toward-zero results. Invalid reached conversions are deliberately reserved for tests after the guard exists.
