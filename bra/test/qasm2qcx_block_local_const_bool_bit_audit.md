# Block-local Boolean and scalar-bit constant assessment

This assessment supports [issue #773](https://github.com/jhpc-quantum/RIKEN-braket/issues/773). OpenQASM requires constant declarations to have compatible compile-time initializers and prohibits later assignment. Scalar `bit` and `bool` values are interchangeable in the specified expression contexts; `bit[1]` is a distinct register type. See [constant expressions](https://openqasm.com/language/types.html#compile-time-constants), [classical bits](https://openqasm.com/language/types.html#classical-bits-and-registers), and [scope](https://openqasm.com/language/scope.html#block-scope).

## Current behavior

The local resolver accepts `const int`, `const uint`, and `const uint[n]`, but rejects local `const bool`, scalar `const bit`, and `const bit[n]`. Its lexical renaming gives constants unique identities and resolves initializer references before introducing the new binding. Local constants have no QCX variable allocation; output traversal tracks declaration visibility separately.

Top-level Boolean and scalar-bit constants use separate value maps. Boolean constants use the general constant evaluator and publish through `__set_constant_variable`; scalar-bit constants use `__declare_constant_scalar_bit`, which checks initializer dependencies before evaluation and publishes only on success. Small probes confirmed that both accept Boolean and scalar-bit constant values and integer constants 0 or 1, reject integer 2, and reject the tested mutable initializers. Their diagnostics differ, so tests should assert the relevant converter error or the established behavior rather than assume a shared error class.

Loop-body validation discovers local constants in declaration order, including in empty bodies, and rejects initializer references to active iterators before unrolling. Initialization traversal and loop expansion can revisit the same declaration. The current idempotence check recognizes only INT and UINT value maps; Boolean and scalar-bit constants need equivalent handling after successful publication. Their values must not be published prematurely, and short-circuited expressions must not hide runtime or invalid dependencies.

Scalar-bit read-only enforcement uses bit-specific assignment handling in addition to the local-constant assignment check. Tests should include assignment and measurement destinations, expressions, conditions, cross-conversion between constant bit and Boolean values, lexical shadowing, forward and self-references, and skipped paths. Confirm `bit[n]` remains excluded, including `bit[1]`, and does not accidentally enter scalar-bit handling.

## Proposed stages

1. Accept initialized local `const bool` and scalar `const bit` declarations in branches, switch arms, and anonymous blocks. Reuse existing evaluation and conversion paths while preserving scope, source order, shadowing, and read-only behavior.
2. Extend repeat-safe discovery and validation to supported loops, including empty and nested loops. Reject runtime- and iterator-dependent initializers before evaluation; test short-circuit expressions and control transfers.
3. Add bra numerical tests using constant conditions and bit expressions, including repeated loop visits and shadowing. Run the converter and block-local numerical suites.
4. Document the supported subset and restrictions. Local `const bit[n]` registers and iterator-dependent constants remain separate work.
