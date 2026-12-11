# Block-local complex constant assessment

This assessment supports issue #779. OpenQASM permits scalar compile-time
constants with compatible constant initializers and prohibits subsequent
assignment. `complex` is shorthand for `complex[float]`, and `real()` and
`imag()` accept complex constant operands in constant expressions. See the
[OpenQASM 3.0 type and constant rules](https://openqasm.com/versions/3.0/language/types.html)
and [block-scope rules](https://openqasm.com/versions/3.0/language/scope.html#block-scope).

## Existing behavior

The local resolver accepts mutable `complex` and `complex[float]`, rejecting
explicitly sized components, but currently rejects all local `const complex`
declarations. Existing lexical renaming resolves initializer references before
introducing a local binding and gives each local constant a unique name.

Top-level complex constants use the existing constant-expression evaluator and
`__const_complex_variable_name_values_map`. Probes accepted `complex` and
`complex[float]`, complex literals, integer, Boolean and scalar-bit constants,
`exp(1im)`, and `real()`/`imag()` of a complex constant. A mutable complex
initializer and a direct self-reference were rejected, in these probes with
`NoVariableNameException`. Existing local dependency validation may report a
different error; tests should follow the local path's established diagnostics.

Top-level `const complex[float[32]]` is accepted without enforcing component
precision or rounding. A top-level non-finite literal was also accepted and
emitted as `inf`. These are existing limitations, not evidence of portable
floating-point or complex semantics. The proposed local subset should support
only `complex` and `complex[float]`; explicitly sized component types and local
complex arrays remain rejected. Do not expand or claim to fix non-finite-value
behavior as part of this task.

## Implementation and validation

- Reuse complex constant evaluation and conversion, publishing the value only
  after evaluating the initializer. Local constants must use no QCX storage.
- Add the complex constant map to repeat-safe discovery: loop validation and
  expansion can revisit the same declaration.
- Preserve shadowing, declaration order and scope exit, and reject assignment,
  runtime or iterator dependencies, including in empty or skipped bodies and
  short-circuit expressions.
- Exercise both supported type spellings, conversions, complex functions,
  `real()` and `imag()`, nested scopes, branches, switch arms, loop transfers,
  and explicitly sized or otherwise unsupported declarations.
- Add numerical checks for complex values and their real/imaginary components,
  including repeated loop visits; document the supported subset and limitations.
