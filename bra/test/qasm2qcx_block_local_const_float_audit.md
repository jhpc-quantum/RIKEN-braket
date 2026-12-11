# Block-local float constant assessment

This assessment supports issue #777. OpenQASM scalar `const` declarations
require compatible compile-time initializers and cannot be assigned afterward.
Inner block declarations have lexical scope and may shadow outer bindings; the
outer binding is restored on exit. See the [OpenQASM 3.0 constant rules](https://openqasm.com/versions/3.0/language/types.html#compile-time-constants)
and [block scope](https://openqasm.com/versions/3.0/language/scope.html#block-scope).

## Existing implementation

The block-local resolver accepts unsized `const int`, `const uint`, `const bool`,
and scalar `const bit`, but rejects every local `const float`. It renames local
bindings uniquely, visits initializers before adding the new name, and shares
declaration discovery across anonymous blocks, branches, switch arms and loops.
Local constants are read-only and have no QCX variable allocation.

Top-level float constants are evaluated through the existing constant expression
visitor and stored in `__const_float_variable_name_values_map`. Probes accepted
floating literals, integer, Boolean and scalar-bit constants, and `sin(pi/2)`;
they rejected implicit complex-to-float conversion. A mutable initializer was
rejected, although its diagnostic was `NoVariableNameException` in the tested
top-level example. Local runtime dependencies should be checked with the
existing local-constant validator; tests should not assume identical diagnostics
between top-level and local paths.

The existing top-level path accepts `const float[32]` but does not enforce its
declared precision or rounding; mutable local floats explicitly reject widths.
Keep all explicitly sized local `const float` declarations rejected in this
issue. A top-level literal `1e309` was accepted and emitted as `inf`: this is
an existing non-finite-value limitation, not evidence of full IEEE or portable
OpenQASM floating-point semantics. Avoid expanding that behavior or claiming
precision guarantees; assess any change to it separately.

## Implementation considerations

- Reuse constant-expression evaluation and the existing float constant map;
  register a value only after its initializer has been evaluated.
- Include float constants in the repeat-visit guard, since loop discovery and
  expansion can revisit declarations. Do not publish fabricated defaults on
  a failed initializer.
- Retain full-syntax checks for self-reference and runtime dependencies,
  including expressions in skipped branches and short-circuit operands.
- Check nested scopes, same-name initializer lookup, branch/switch isolation,
  zero-iteration loops, expanded/runtime loops and `break`/`continue`.
- Test conversions, supported mathematical functions and gate parameters,
  invalid initializers, reassignment and visibility after scope exit.
- Document the unsized subset and its existing float semantics; numerical
  execution should verify both classical results and quantum amplitudes.
