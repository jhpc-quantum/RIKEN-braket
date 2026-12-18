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
length. Alias-to-alias composition uses the same representation. Reject runtime-dependent selectors,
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

## Loop-local aliases (#870)

The block-local resolver assigns distinct names to aliases and resolves their
sources before introducing their bindings. The loop-body validator recognizes
declarations in source order, resolves their static mappings for later
statements, and isolates those temporary bindings from other scopes and
conversion passes. It checks skipped bodies without reading runtime bits,
emitting instructions, or inventing a loop-iterator value.

The existing static-selection resolver rejects iterator-dependent selectors;
retain that restriction even when a loop is expanded at conversion time.
Runtime selectors, runtime alias indexing, qubit aliases, and array aliases remain
outside this task. Test shadowing, repeated loop entry, alias-to-alias sources,
constant sources and attempted writes, nested iteration, and use outside scope.

## Runtime single-bit alias reads (#872)

Recognize a scalar runtime index on an active static bit-register alias before
attempting static alias expansion. Describe it using the already-resolved
ordered `_StaticBitSelection` and the unevaluated index expression; retain the
original source register, duplicate positions, and alias width. Name resolution
and iterator shadowing must match existing static alias reads. Width and type
checks must not evaluate the index or emit QCX while validating a skipped body.

At execution, evaluate the `INT` or `UINT` index once. Reuse the existing index
capture's checked conversion, bounds assertions against the alias width, and
negative-index normalization. In particular, bra rejects UINT values outside
the INT range during `:INT:` conversion; they must not become negative indices.
Create an ordered position table, load the mapped source position, then read the
live mutable source bit or use the constant-register lookup. A one-bit source
uses scalar QCX storage, but its alias index still requires bounds checks.
Preserve all temporaries until their final use and apply existing output and
allocation limits when generating position tables.

Integrate scalar reads in assignments, initializers, conditions and supported
expressions, including loop-local and nested aliases. Test both bounds,
negative indices, UINT conversion, duplicate and reordered positions, constant
and mutable sources, one-bit registers, skipped paths, source updates, shadowing,
and an index expression requiring temporary storage. Runtime writes and
runtime alias range or set selections remain separate work.
