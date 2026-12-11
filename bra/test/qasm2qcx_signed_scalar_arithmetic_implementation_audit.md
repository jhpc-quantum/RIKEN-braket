# Signed scalar arithmetic: implementation-path assessment

This Stage 1 assessment supports issue #790 and the agreed initial
[signed-arithmetic contract](qasm2qcx_signed_arithmetic_contract.md). It maps
the current implementation without changing converter behavior.

## Guards and type information

The converter rejects binary operations involving narrow sized signed scalars
in three paths: the general `visit` entry point, `__loop_expression_info`, and
`__validate_bitwise_types`. All three currently use
`__mentions_sized_signed_scalar`, which recursively examines scalar
identifiers and sized signed casts. Simply deleting or weakening this guard
would expose operations and operand types outside the agreed subset.

`__signed_declaration_types` records sizedness and width for signed scalar
declarations; `__classical_source_types` and `__constant_source_types` retain
source types. Active iterator bindings shadow source declarations and require
separate consideration. Narrow signed array elements are identified through
the separate `__mentions_narrow_signed_array` path, but a probe confirmed that
some array-element arithmetic is already accepted and emitted as native INT.
Do not accidentally broaden or claim to resolve that existing behavior.

An eligibility check for this issue should admit only recursively supported
signed scalar values, integer literals and binary `+`, `-`, `*`, with native
INT intermediates. It must reject or preserve existing rejection for mixed
UINT, array elements, unsupported casts and operators, and iterator cases
whose signed-width metadata is unavailable. The same classification must be
used in ordinary traversal, loop type validation, and skipped-path validation.

## Evaluation and assignment

`__visit_binary_expression` currently visits the **right operand before the
left operand** for ordinary arithmetic, then emits an operation on a temporary.
For example, on a 32-bit host the probe
`int a=2147483647; int b=-2147483648; int out=(a+1)+(b-1);` emits the
`b-1` operation before `a+1`. The earlier contract says to preserve the
converter's established evaluation order, while OpenQASM 3.0 describes
left-to-right expression evaluation. These are distinct statements. The
initial signed-only subset should not silently claim to settle or change
general expression evaluation order; tests and documentation should make the
observed order and any chosen scope explicit. A separate review may be needed
if strict specification order is required for competing runtime errors.

The ordinary arithmetic lowering and constant folding already have native INT
overflow checks. However, a narrow signed constant is represented as an INT
literal after declaration, so eligibility and intermediate checks must retain
enough source metadata to avoid silently admitting an excluded expression or
folding an out-of-domain operand. Existing constant and runtime mechanisms
have different execution/error paths; verify their values and reached versus
skipped failure behavior independently.

`__emit_sized_signed_scalar_assignment` evaluates the complete expression,
then applies `__emit_signed_scalar_conversion` and writes the destination.
This is the appropriate destination boundary for the agreed contract. Its
array-read restriction and the compound-assignment guards must remain intact.
Unsized destinations use their existing native INT assignment path.

## Implementation test boundaries

- `int[8] a=127; int r=a+a;` must produce 254; assigning the same completed
  expression to `int[8]` must store -2. Include nested expressions and mixed
  signed widths, constants and runtime values, and `int[1]`/native widths.
- Reached native intermediate overflow must fail; skipped branches and
  short-circuit operands must not run arithmetic checks. Static names and types
  remain validated, including in empty loops.
- Verify RHS evaluation completes before changing a destination, including
  self-assignment and failure paths. Check temporary cleanup after errors.
- Retain explicit rejection or existing behavior for UINT operands, array
  reads, unary operations, `/`, `%`, `**`, shifts, bitwise operations and
  compound assignment; cover nested excluded expressions and explicit casts.
- Exercise the three validation/traversal paths with ordinary blocks, branches,
  expanded loops, runtime loops and empty loops. Include shadowing and active
  iterators without inventing width metadata.

No implementation changes are made in this stage.
