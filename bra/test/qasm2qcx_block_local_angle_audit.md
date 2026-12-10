# Block-local angle assessment

This assessment supports [issue #761](https://github.com/jhpc-quantum/RIKEN-braket/issues/761). The [OpenQASM angle rules](https://openqasm.com/language/types.html#angles) and [scope rules](https://openqasm.com/language/scope.html) were checked before this issue was opened.

## Current behavior

The local resolver rejects `angle` declarations. For supported local types it resolves initializer references before introducing the new binding, chooses a unique identifier, and allocates storage once before program instructions. Initializers execute at the declaration site. Width expressions for local UINT and bit registers are also resolved before binding; angle widths need the same treatment.

Global scalar angles use QCX `UINT` storage with separate `_AngleType` metadata in `__angle_variable_types`. Metadata contains effective width and whether it was explicit. `__angle_type` accepts an unsized type at native UINT width or an explicitly sized type with a constant integer width in `1..QCX_UINT_WIDTH`; runtime widths and active loop iterators are rejected. Scalar initializers use `__emit_angle_copy`, which requires destination metadata and reuses angle/float conversion lowering. The [converter guide](../qcx/qasm2qcx.md#scalar-angles) describes the existing conversions and limitations.

The initial traversal registers global angle metadata at its declaration. Its local-declaration path currently records only local UINT widths and bit-register metadata. Merely admitting local angles would therefore leave the renamed identifier without the metadata needed by initialization, expressions, selections, gate parameters, and assignments.

Loop bodies have a separate non-evaluating validation path, including for zero iterations. Local angle width metadata must be discovered there as well as during the initial declaration traversal. The validator currently applies integer-oriented local initializer checks; an angle-specific path must check the supported float/angle and explicit bit-register conversions without emitting instructions or evaluating skipped runtime expressions.

## Proposed approach

1. Accept initialized scalar `angle` and `angle[n]` locals. Resolve width references before the new binding is introduced, using the renamed declaration in the copied AST. Register each renamed local's `_AngleType` at declaration discovery, before any dependent initializer or subsequent operation uses it. Do not infer metadata from the original source identifier when it can be shadowed.
2. Reuse existing QCX `UINT` allocation and `__emit_angle_copy` initialization. Check unsized and sized locals, width changes, nested shadowing, gate arguments, and invalid initializers outside loops.
3. Discover and validate local widths in empty and runtime loop bodies, retaining explicit-sizedness and rejecting iterator-dependent or otherwise invalid widths. Check initializer types and selections without executing skipped values. Test nested scopes, repeated visits, control transfers, and reached versus skipped runtime checks.
4. Verify angle bits, quantization, width conversion, and a gate operation with bra; document the supported subset and run converter and numerical suites.

Tests must cover a constant used as a local width when a local declaration or loop iterator shadows the same source name, so metadata is not accidentally recomputed in the wrong scope. Also verify that all locals, including those in unvisited bodies, have metadata before later allocation and lowering. Uninitialized local angles and local arrays remain outside this issue.
