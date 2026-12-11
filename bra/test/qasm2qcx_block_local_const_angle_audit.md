# Block-local angle constant assessment

This assessment supports issue #781. OpenQASM angle values have fixed-width
modular representations; `angle[n]` specifies their precision and unsized
`angle` uses the implementation's default. Scalar constants require compatible
compile-time initializers and cannot be assigned later. See the [OpenQASM 3.0
angle and constant rules](https://openqasm.com/versions/3.0/language/types.html)
and [block scope](https://openqasm.com/versions/3.0/language/scope.html#block-scope).

## Existing behavior

The local resolver accepts mutable `angle` and `angle[n]` but rejects local
angle constants. For mutable angles and local unsigned constants, it resolves
width names before adding the declaration's binding. The same order is needed
for local angle constants so that a width and initializer can both refer to an
outer name shadowed by the declaration. A self-reference without an outer
binding must remain invalid.

Top-level constant angles are represented by `_ConstantAngle` values in
`__const_angle_values`, rather than by QCX runtime storage. Their declaration
path computes the angle type, checks initializer dependencies, quantizes or
converts the constant, and publishes the value and source type on success.
Unsized angles use the native QCX UINT width; explicit widths must be constant
integers in `[1, QCX_UINT_WIDTH]`. Angle-to-angle conversion and bit casts use
the existing width-specific rules described in `qasm2qcx.md`.

Probes accepted sized and unsized angle constants, constant width names, and a
matching-width bit cast. Runtime widths, an excessive width, runtime angle
initializers, direct integer initialization, assignment to a constant, and
self-references in the initializer or width were rejected. A zero literal width
was rejected by the parser. A local angle constant was rejected by the scope
resolver before reaching these checks.

## Implementation considerations

- Resolve a local angle's width expression and initializer before introducing
  its identifier; enforce the same width and initializer rules as top-level
  constants without allocating QCX storage.
- Include `__const_angle_values` in repeat-safe local discovery. The value
  must be published only after successful width and initializer validation.
- Reject iterator-dependent widths during loop validation, including empty
  loops. Runtime widths and initializer dependencies must also be rejected.
- Preserve lexical shadowing, source order, and constant-angle write protection,
  including indexed or selection writes and skipped bodies.
- Exercise unsized and sized constants, width shadowing, matching bit casts,
  angle operations and gate parameters, nested branches and loops, and
  `break`/`continue`. Add numerical checks for bit patterns and amplitudes.
- Keep existing angle-width, conversion, quantization, and non-finite-value
  semantics; do not imply support for unresolved angle features.
