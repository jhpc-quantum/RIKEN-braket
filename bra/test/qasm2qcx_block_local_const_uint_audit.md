# Block-local unsigned constant assessment

This assessment supports [issue #771](https://github.com/jhpc-quantum/RIKEN-braket/issues/771). OpenQASM requires constant initializers and compile-time type widths; the converter's existing UINT policy is documented under [unsigned integers](../qcx/qasm2qcx.md#unsigned-integers).

## Current behavior

The local resolver currently accepts only unsized `const int` declarations. It visits the initializer before binding the local name, assigns a unique identifier, and keeps local constants separate from mutable QCX storage. To support sized local UINT constants, it must also resolve the width expression before introducing the binding, as it already does for mutable UINT declarations.

Top-level UINT constants use `__const_uint_types` for effective width and sizedness, and `__const_uint_variable_name_values_map` for values. `__unsigned_integer_type` validates a positive compile-time width no greater than native QCX UINT width and rejects active iterator dependencies. `__set_constant_variable` normalizes values to that width. Probes confirm that `const uint[4] N=17` becomes 1 and `const uint[4] N=-1` becomes 15; floating-point initializers are rejected. Local UINT constants are currently rejected.

Local constant loop validation runs even for empty bodies, rejects initializer references to active iterators, and invokes declaration discovery in lexical order. Discovery can be revisited by validation and expansion. Its current idempotence check only recognizes the INT value map; UINT constants need an equivalent check after successful publication. Otherwise repeated visits can cause duplicate registration. The UINT width must be validated against the validator's explicit iterator set before discovery or a cached value can bypass the check: an empty outer loop may have no active runtime binding to inspect.

Initializer and type references must use the renamed declaration from the copied AST, not stale original names. Local shadowing must preserve outer width and initializer bindings; the self-reference fix must continue rejecting unbound self-references. Constants need no QCX storage and must retain source-order visibility and read-only behavior.

## Proposed stages

1. Accept initialized `const uint` and `const uint[n]` locals, visiting their width and initializer before binding. Reuse scalar UINT constant evaluation, normalization, and metadata; keep all other local constant-type restrictions.
2. Test shadowing, unsigned operations and casts, local constants in register and scalar widths, conversion rules, and invalid declarations. Verify no QCX storage is emitted for constants.
3. Validate and discover widths and values in runtime, expanded, nested, skipped, and empty loops. Reject iterator-dependent widths and initializers even when an iterator has an expanded value. Verify repeated traversal is idempotent and assignments to constants remain invalid.
4. Run bra numerical tests for representative widths, normalization, scope, and loop behavior; document the supported subset and run the converter suite.

Wider-than-native UINT constants, iterator-dependent constants, and other local constant types remain outside this issue.
