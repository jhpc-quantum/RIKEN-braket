# Block-local complex assessment

This assessment supports [issue #759](https://github.com/jhpc-quantum/RIKEN-braket/issues/759). It records the specification, current behavior, and a proposed initial scope.

## Specification

OpenQASM defines `complex[float[n]]` with two `float[n]` components. `complex` is synonymous with `complex[float]`, whose component precision is target-defined. `real` and `imag` extract the respective components. Complex values rank above float and integer values in the usual arithmetic conversions; mixing special types requires the applicable explicit conversion rules. See [complex numbers](https://openqasm.com/language/types.html#complex-numbers) and [casting specifics](https://openqasm.com/language/types.html#casting-specifics).

Classical variables may be initialized at declaration; an uninitialized value is undefined. Blocks inherit enclosing scope, and inner declarations may shadow outer bindings. The reviewed scope text does not explicitly settle which binding is used in a same-name initializer. The converter currently resolves an initializer before introducing its local binding. See [types](https://openqasm.com/language/types.html#variables) and [scope](https://openqasm.com/language/scope.html).

## Current converter

The local resolver rejects all complex declarations. Supported local declarations are renamed, allocated once, and initialized where control reaches them. The existing scalar declaration path allocates `complex` as QCX `COMPLEX` and uses the shared assignment conversion and expression lowering. Loop-body validation currently applies integer-oriented type checks to complex locals and will need a dedicated check without evaluating skipped expressions.

Global complex values use native QCX `COMPLEX` storage. The converter guide states that explicit component widths are not enforced. Runtime component precision depends on the bra configuration, while constant calculations use Python precision. These facts should not be presented as support for every specified IEEE width.

Small global probes accepted `complex`, `complex[float]`, and `complex[float[32]]`, as well as invalid zero and runtime-valued component widths without enforcing them. They accepted scalar bit and Boolean initializers and rejected implicit angle-to-complex conversion. These probes characterize the converter, not full OpenQASM conformance. The parser represents `complex` with no base type and `complex[float]` with an unsized `FloatType`; explicitly sized components have a nonempty float size.

## Proposed first implementation

1. Support initialized mutable scalar `complex` and `complex[float]` locals in branches, switch arms, anonymous blocks, and supported loops. Both have target-defined component precision. Reject explicitly sized or unsupported component types, including in skipped bodies.
2. Reuse the existing scalar `COMPLEX` assignment and expression paths, subject to tests of each initializer form and scope. Preserve initializer-before-binding and one allocation per local, with initialization on every reached visit. Test numeric, Boolean, scalar-bit, and complex sources and reject unsupported angle or register forms.
3. Adapt loop validation to the supported conversion rules without evaluating skipped operations. Verify repeated initialization, shadowing, `break` and `continue`, and reached versus skipped runtime errors. Check real and imaginary components through bra numerical tests.
4. Document the supported forms and the target-dependent precision; run the converter and block-local numerical suites.

Explicitly sized components need a separate precision and width-validation decision: accepting them without enforcing precision would extend a known global limitation. Uninitialized locals and local arrays are outside this initial scope. The exact expression and conversion subset should be confirmed during implementation, including differences between loop validation and ordinary expression lowering.
