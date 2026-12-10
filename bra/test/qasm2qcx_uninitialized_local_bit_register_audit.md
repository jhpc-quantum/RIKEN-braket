# Uninitialized local bit-register assessment

This assessment supports [issue #765](https://github.com/jhpc-quantum/RIKEN-braket/issues/765). OpenQASM permits uninitialized classical variables, whose values are undefined, and distinguishes scalar `bit` from `bit[1]`. Its types section calls bit registers static arrays of bits, while its scope section prohibits local arrays without explicitly resolving that wording for bit registers. The converter already supports initialized local bit registers; this issue extends that existing interpretation. See [types](https://openqasm.com/language/types.html#classical-bits-and-registers) and [block scope](https://openqasm.com/language/scope.html#block-scope).

## Current behavior

The local resolver rejects a `bit[n]` declaration without an initializer before either converter pass. Small probes confirm that anonymous-block declarations and declarations in empty loops are rejected, while an initialized local register is accepted.

For initialized local registers, the resolver visits the width before binding the local name and checks the initializer's syntactic form. During the initial traversal, `__discover_local_bit_register` calls `__bit_type_size`, validates the initializer, and records the width in `__bit_register_source_sizes`. The helper requires a positive constant integer. The output pass uses the recorded size to allocate the local slot and records sized-register identity even when the width is one.

Empty loops use `__validate_loop_body` to discover local register widths even when the body is not expanded. This path rejects widths depending on an active iterator before calling discovery. It currently calls discovery only for supported initializer forms; a missing initializer would fall through to rejection. Before output, every renamed local register needs a recorded width, including declarations in skipped and empty bodies.

`__discover_local_bit_register` currently assumes it has an initializer. The initial traversal and loop validator must both discover the width for an absent initializer without entering the initializer-specific checks, and must retain existing checks for initialized registers. Width validation must happen before a cached result can hide an active iterator dependency. The output declaration path already returns without an assignment for a missing initializer.

## Proposed implementation and tests

1. Accept a missing local register initializer, while retaining existing restrictions for unsupported nonempty initializer forms. Resolve its width before binding the local name.
2. Discover and store width metadata without inspecting an initializer in both traversal and loop validation. Reject zero, runtime, iterator-dependent, or otherwise invalid widths under the existing converter rules, including in empty loops. Preserve `bit[1]` register identity.
3. Test assignment before reading through whole-register and per-bit writes, shadowing, nested blocks, repeated visits, `break` and `continue`. Verify no declaration-site initialization is generated and use bra numerical tests for representative widths and loop forms. Do not assert a value for an uninitialized bit.
4. Update the guide and run converter and numerical suites. Document that every bit read must have been assigned on that visit; neither zero initialization nor retained values are promised.

Definite-assignment analysis, runtime detection of undefined reads, and general local `array` declarations remain outside this issue.
