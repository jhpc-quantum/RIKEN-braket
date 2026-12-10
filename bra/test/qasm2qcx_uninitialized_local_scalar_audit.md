# Uninitialized local scalar assessment

This assessment supports [issue #763](https://github.com/jhpc-quantum/RIKEN-braket/issues/763). The [OpenQASM variable rules](https://openqasm.com/language/types.html#variables) describe an uninitialized classical value as undefined; [scope rules](https://openqasm.com/language/scope.html) allow implementation-defined storage allocation. Programs must assign before reading and must not rely on a value from a previous visit to a loop body.

## Current behavior

The block-local resolver accepts mutable unsized `int`, `uint`/`uint[n]`, unsized `float`, `complex`/`complex[float]`, `angle`/`angle[n]`, `bool`, scalar `bit`, and certain initialized `bit[n]` registers. Other widths and types are separately restricted. It requires an initializer except for unsized `int` outside loops; initialized bit registers have a dedicated initializer check.

Small converter probes using a declaration followed by an assignment confirm that only an uninitialized local `int` outside a loop is accepted among the proposed scalar types. All tested scalar types are rejected in an empty loop. An uninitialized local `bit[n]` is also rejected and is outside this issue's scalar scope.

The resolver renames supported locals and registers their source types. During initialization traversal, local UINT and angle widths are resolved at the declaration; empty loop-body validation also discovers those widths. On the output pass, each local gets one QCX storage slot before instructions, and `visit_ClassicalDeclaration` already emits no assignment when the initializer is absent. Scalar bit and Boolean storage use QCX `INT`; angle storage uses QCX `UINT` with separate angle metadata.

Two checks prevent the proposed support: the resolver rejects absent initializers for most types and in loops, and the loop-body validator requires an expression. Any change must preserve width checks before accepting a missing initializer, including invalid or iterator-dependent widths in empty loops. It must retain the special bit-register branch and not accidentally accept uninitialized registers or new types. Existing diagnostics and tests that require scalar initializers will need updating; initialized behavior must remain unchanged.

## Proposed implementation and verification

1. Accept a missing initializer for the supported scalar types in the local resolver, including loops. Continue rejecting unsupported types, explicit float/complex widths, and uninitialized `bit[n]`. Preserve declaration-order name lookup and width resolution before binding.
2. In loop validation, discover and validate UINT and angle widths before accepting an absent initializer. Do not evaluate an expression or emit an initialization instruction. Test ordinary, nested, empty, and skipped loops, shadowed constants, invalid widths, and supported type restrictions.
3. Test assignments before reads for every supported scalar type in branches, switch arms, anonymous blocks, and loop forms; include repeated visits and control transfers. Run generated QCX through bra for representative scalar types and confirm no declaration-site reset is emitted. Never assert an output from an uninitialized read.
4. Update the guide's local-type sections and numerical-test description. State that values are undefined until assigned on the current visit and that neither zero initialization nor retained storage is promised. Run the converter suite and relevant bra numerical tests.

Definite-assignment analysis, runtime detection of undefined reads, uninitialized bit registers, local arrays, and wider/sized types not already supported remain outside this issue.
