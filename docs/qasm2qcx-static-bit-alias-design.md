# Static classical-bit aliases: implementation plan

Issue #868 introduces a bounded subset of OpenQASM `let` aliases for
classical bit registers. The converter currently rejects every alias statement.
The parser represents a whole-register source as an identifier, a range as an
index expression containing a range definition, and an index set as an index
expression containing a discrete set.

## Representation and scope

Resolve a supported alias to an ordered sequence of references to original bits,
not their values. A source update must therefore be visible through the alias,
and a write through a mutable alias must update the source. Preserve source
immutability for constant registers. Integrate aliases into the existing name
and block-scope machinery, including collision and visibility checks; leaving a
scope must discard its aliases without discarding the underlying bits.

Start with a whole classical bit register and nonempty, compile-time-known
ranges and index sets of a single register. Preserve order and negative-index
normalization. Validate bounds at conversion time. Further indexing of an
alias should resolve against its mapped length, not the original register's
length. Determine whether alias-to-alias composition can share the same
representation before accepting it. Reject runtime-dependent selectors,
qubit aliases and classical-array aliases explicitly.

Repeated source positions need a deliberate rule for writes: do not silently
accept a destination which the existing selection machinery rejects. Check the
specification and existing selection behavior before defining broader support.
Concatenation is outside the initial subset; overlapping concatenation is
prohibited by the specification.

## Consumers and validation

Implement reads before writes and loops. Reuse existing static-selection and
bit-register lowering where possible, but ensure assignments snapshot their
right-hand side before writing overlapping destinations. Loop traversal must
follow alias index order and use the existing iterator-value semantics. Reject
unsupported consumers rather than copying the source or producing partial QCX.

Test source mutations before alias reads, writes through mutable aliases,
constant-source write errors, selection order, overlapping assignments, nested
scopes, skipped paths, bad indices, and alias use after scope exit. Add numerical
execution tests for representative read/write and loop cases. Update the user
documentation when the supported subset is implemented.

References: [OpenQASM 3.1 register slicing](https://openqasm.com/versions/3.1/language/types.html#register-concatenation-and-slicing)
and [for-loop semantics](https://openqasm.com/versions/3.1/language/classical.html#for-loops).
