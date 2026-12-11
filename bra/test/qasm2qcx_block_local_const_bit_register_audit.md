# Block-local constant bit-register assessment

This assessment supports issue #784. Local `const bit[n]` is planned as a
converter extension alongside mutable local bit registers. The published
OpenQASM 3.0 and 3.1 specifications describe registers as arrays and require
arrays to be global; see [converter documentation](../qcx/qasm2qcx.md#block-local-bit-registers)
and the [OpenQASM 3.0 array rules](https://openqasm.com/versions/3.0/language/types.html#arrays).

## Existing behavior

The block-local resolver supports mutable `bit[n]` and scalar `const bit`, but
rejects local `const bit[n]`. Mutable register widths are resolved before the
new binding is introduced. The constant resolver must likewise visit the width
and initializer before adding the local binding, preserving outer-name
shadowing and rejecting self-reference without an outer binding.

Top-level constant registers are represented by `_ConstantBitRegister` values
in `__const_bit_register_values`, without runtime QCX storage. Their declaration
path resolves a positive constant integer width, verifies that the source has
matching register width and no runtime dependency, evaluates the register
expression, and publishes the value only on success. Probes accepted bit-string
literals, copies, static selections, complement, rotation and an explicit UINT
cast. Mismatched widths, a mutable source, self-reference, and writes through a
bit selection were rejected. A mutable width was also rejected, although that
top-level probe reported `NoVariableNameException`; local error classes should
follow the established local checks.

## Implementation considerations

- Add register constants to the resolver, visit their width before binding the
  identifier, and include the constant-register map in repeat-safe discovery.
- Do not run the scalar `__loop_expression_info` check on a whole-register
  initializer: it rejects a constant register in a scalar expression. Reuse
  the existing register width, value, and runtime-dependency checks instead.
- Check width expressions for active loop iterators before evaluation, even in
  empty loops; do the same for initializer dependencies. Be careful with nested
  loops and shadowed iterator names.
- Audit source-order visibility: register helpers use
  `__declared_constant_variables` during output traversal, and loop validation
  may inspect nested and skipped bodies more than once. Avoid premature
  publication or allowing out-of-scope/forward references.
- Preserve read-only rejection for whole-register writes, compound operations,
  indexed and selection writes, and measurement destinations.
- Test both singleton and wider registers, constant expressions, copies,
  static selections and supported runtime consumers. Cover shadowing, width
  dependencies, skipped paths, repeated loop visits, and control transfers.
  Add numerical checks and document this subset as an extension.
