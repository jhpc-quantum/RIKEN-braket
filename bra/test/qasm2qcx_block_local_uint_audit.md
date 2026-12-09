# Block-local unsigned integer assessment

This assessment supports [issue #755](https://github.com/jhpc-quantum/RIKEN-braket/issues/755). It records specification requirements, current converter behavior, and a proposed implementation scope.

## Specification

OpenQASM provides `uint[N]` and an unsized `uint` with target-defined precision. Explicitly sized and unsized types are distinct for casting, and bit-level operations require a specified width. Classical variables may have declaration initializers, and the grammar also permits declarations without one. [OpenQASM 3.1 types](https://openqasm.com/versions/3.1/language/types.html#integers), [grammar](https://openqasm.com/grammar/index.html).

Standard-type promotions and conversions follow C99-like rules. The specification makes the exact behavior of an out-of-range precision-losing standard-type cast implementation-specific and requires documentation. Same-width signed/unsigned round trips are expected to preserve bit ordering. [OpenQASM 3.1 casting](https://openqasm.com/versions/3.1/language/types.html#casting-specifics).

Local blocks inherit enclosing bindings. Inner declarations can shadow them until the inner scope ends. Loop iterators are scoped to the loop body, and switch arms have separate scopes. The reviewed scope text does not explicitly settle which binding an initializer uses when it shares its declaration's name. The converter currently resolves local initializers before introducing the new binding. [OpenQASM scope](https://openqasm.com/language/scope.html), [OpenQASM 3.1 classical instructions](https://openqasm.com/versions/3.1/language/classical.html).

## Current converter

The local resolver accepts unsized `int`, `bool`, and `bit` declarations, and rejects local `uint`. It gives local declarations unique names and resolves initializer references before introducing each binding. Local QCX storage is declared once before program instructions. Initializer instructions are emitted where control reaches the declaration.

Global scalar `uint` and `uint[N]` use native QCX `UINT` storage. The converter records both width and whether it was explicitly specified. Unsized `uint` uses the converter host's native unsigned width `W`; explicit widths must be compile-time integers in `1..W` and cannot depend on loop iterators. The existing host and backend must have compatible integer representations. [Converter unsigned integer rules](../qcx/qasm2qcx.md#unsigned-integers).

The documented scalar policy normalizes unsigned assignment and integer conversions modulo the target width. Narrow values use masks after assignments and intermediate unsigned operations. Floating-point and complex assignments require explicit casts; supported casts truncate the real value toward zero, check the native range, and then mask for a narrow target. Runtime conversion checks occur where the expression is evaluated.

Local declarations are registered before the conversion passes, but the current local discovery path does not register unsigned width metadata. Global `uint` declarations populate `__uint_variable_types` in declaration scope. The assignment path uses this metadata for masking, so merely accepting `ast.UintType` in the resolver would leave sized locals incomplete. Width expressions also need lexical resolution before the new name is bound, and width discovery must cover empty loop bodies.

The loop-body validator visits skipped and empty bodies. Its current generic local initializer check accepts INT, UINT, or BOOL expression types; it needs review against the existing UINT declaration conversion paths and supported scalar-bit and explicit-cast cases. Runtime expression evaluation and normalization must remain at the declaration site, where a preceding branch or loop transfer can bypass them.

## Proposed first implementation

Support mutable scalar `uint` and `uint[N]` locals with explicit initializers in branches, switch arms, anonymous blocks, and supported loops. Reuse existing scalar UINT conversion, expression, and masking behavior. Capture width metadata in declaration scope under the renamed local identifier, validate it in empty bodies, and reject unsupported widths consistently with global declarations. Preserve initializer-before-binding behavior and one storage allocation per local, with initialization on every reached visit.

Implement and verify this in stages:

1. Add declaration-scope width discovery, storage, and initialization outside loops. Cover sized and unsized variables, shadowing, conversion, and width errors.
2. Support loop bodies, including empty and nested loops, iterator shadowing, and transfers that bypass initialization. Check metadata used by subsequent UINT expressions and assignments.
3. Run generated QCX through bra to verify repeated initialization, narrow-width masking, and reached versus skipped conversion failures.
4. Document the supported subset and run the converter and block-local numerical suites.

Declarations without initializers need a separate policy decision, especially for repeated visits. Widths above native UINT and broader signed-width promotion issues remain under #674. The specification's general casting and assignment passages should be checked alongside each candidate implicit conversion before extending existing behavior.
