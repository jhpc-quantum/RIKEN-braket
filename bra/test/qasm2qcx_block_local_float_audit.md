# Block-local floating-point assessment

This assessment supports [issue #757](https://github.com/jhpc-quantum/RIKEN-braket/issues/757). It records the specification, current behavior, and a proposed initial scope.

## Specification

OpenQASM describes `float[n]` as an IEEE 754 floating-point type of the specified size. An unsized `float` uses target-defined precision and is a distinct type for casting. Runtime manipulation may not be available on every target. See [floating-point types](https://openqasm.com/language/types.html#floating-point-numbers) and [casting](https://openqasm.com/language/types.html#casting-specifics).

Blocks introduce scopes that inherit enclosing bindings; shadowed names become visible again after leaving the inner scope. The scope text reviewed does not explicitly settle which binding an initializer uses when it shares its declaration's name. The converter currently resolves local initializers before introducing the new binding. See [scoping](https://openqasm.com/language/scope.html).

## Current implementation

The local resolver rejects `float` declarations. It renames supported locals, resolves initializer references before binding the new name, and requires initializers for non-`int` locals. The converter allocates local storage once and emits initialization where execution reaches the declaration. This mechanism should be examined for float expressions, including control transfers and repeated loop visits.

Global scalar floats use QCX `REAL`. The documented current policy does not enforce declared OpenQASM float widths; `float[32]` does not add single-precision rounding. Constant calculations use Python floating-point precision, and runtime behavior depends on the bra build. This is a compatibility limitation, not an implementation of every IEEE precision. See [the converter guide](../qcx/qasm2qcx.md).

In small global-declaration probes, the converter accepted `float`, `float[32]`, `float[0]`, and a runtime-valued width without enforcing the width. It accepted integer and Boolean initializers, rejected implicit scalar-bit and complex initializers, and accepted an explicit runtime `float(complex)` conversion. These probes characterize current behavior; they do not establish that all such forms conform to OpenQASM or work in local scopes.

Loop validation currently applies the integer-oriented initializer type check to local declarations. It must be adapted to accept supported float initializers, validate names and types even in empty loops, and avoid evaluating runtime operations in skipped paths. Existing expression and assignment lowering should be reused where its behavior is appropriate; conversion support in loop validation and execution must be checked separately.

## Proposed scope and stages

1. Support initialized mutable scalar **unsized** `float` locals in branches, switch arms, anonymous blocks, and supported loops. Use one QCX `REAL` slot per local; retain existing lexical resolution and emit initialization on each reached visit.
2. Reuse supported global scalar float initializers and conversions where feasible, and explicitly reject unsupported forms. Validate empty and skipped loop bodies without evaluating their runtime expressions.
3. Verify shadowing, nested scopes, gate parameters, repeated visits, `break`/`continue`, and reached versus skipped runtime errors with converter tests and bra numerical execution.
4. Document the supported subset and run the converter and block-local numerical suites.

Explicitly sized float locals should initially be rejected: the current global width behavior does not enforce their specified precision and even accepts invalid or runtime widths. Enabling them consistently needs a separate precision and width-validation decision rather than silently extending that limitation. Uninitialized local floats and local arrays are outside this initial scope. Test actual backend behavior before assuming a particular `REAL` precision or a runtime domain error.
