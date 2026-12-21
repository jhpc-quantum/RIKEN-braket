# Static classical-bit aliases: implementation plan

Issue #868 introduced a bounded subset of OpenQASM `let` aliases for
classical bit registers.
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
and an index expression requiring temporary storage. Runtime single-bit writes
and index-set selections are addressed below; runtime alias range iteration is
addressed in #889.

## Runtime single-bit alias destinations (#874)

Runtime-indexed alias destinations support plain and bitwise compound
assignments and scalar measurement. Like ordinary runtime bit destinations,
they capture and retain the mapped position while the RHS is evaluated or the
qubit is measured. The specification sections reviewed do not establish a
required order between destination-index and RHS evaluation.

Recognize a scalar runtime destination before static alias-selection handling.
Reuse the static alias mapping, validate index type and scope without emitting
code, and reject constant sources even when the containing path is skipped.
At execution, capture the index once, check and normalize it against the alias
width, and map it to a source-bit position. Keep the mapped position reserved
until the complete assignment, compound assignment, or measurement has used
it; release it on success and failure. The position table and original alias
index can be released once the mapped position is safely captured.

For a scalar destination, repeated positions in the alias are valid: exactly one
bit is selected. Multi-position destinations retain their existing duplicate
checks. Preserve checked UINT-to-INT conversion, bounds assertions, one-bit
source storage, and short-circuit/skipped-path behavior. Test that RHS reads
and index computations cannot overwrite the reserved destination temporary,
including when the RHS reads the same alias or source register. Also test
source and iterator shadowing, local aliases, measurement, errors, and resource
cleanup. Runtime alias index-set assignments are addressed below; range
destinations and dynamically declared aliases remain outside this task.

## Runtime index-set alias reads (#878)

An index set with a runtime entry can read through a static alias in the
supported direct-register contexts, including initializers, assignments,
register expressions, comparisons, `popcount`, and iteration. Skipped and
empty loop bodies still validate the alias and its indices.

Represent the ordered static alias-to-source mapping separately from the
unevaluated set entries and their integer types. The number of set entries is
the result width, including for a singleton set. Validate source visibility,
shadowing, types, and resource limits without evaluating indices or emitting
QCX. Check runtime indices against the alias width, not the source width. The
original source width still governs storage access and constant-bit lookup.

Capture every set entry once, in existing runtime-set order, before reading any
source bit. Normalize each captured index and map it through the static alias
positions; preserve order and repetitions even when different alias positions
refer to the same source bit. Then snapshot the selected live mutable bits or
extract them from the constant source. Keep the captured state and snapshots
alive until the consumer finishes, and preserve caller-owned temporaries on
success and failure. Source-name shadowing must not change the alias's binding.

Reuse existing register-expression consumers where feasible, while retaining
explicit errors for unsupported consumers. A loop captures its mapped positions
once and reads the original source bit on each iteration, so later visits see
source updates. Check INT and UINT
boundaries, checked UINT conversion, one-bit sources, nested and loop-local
aliases, skipped paths, output limits, and temporary cleanup. Runtime index-set
destinations were subsequently addressed for plain assignment as described
below. Runtime alias range iteration is addressed in #889; runtime-dependent
alias declarations remain separate work.

## Runtime index-set alias assignments (#880)

Plain assignment captures each destination index against the alias width,
then maps the captured indices to original register positions. Check the
mapped positions for duplicates, since distinct alias indices can designate
the same source bit. Only after those checks succeed does the converter
evaluate and snapshot the matching-width RHS; it then writes in selection
order. This preserves overlapping copies and leaves unselected bits intact.
Destination capture remains owned until the writes finish, while error and
success paths preserve caller-owned temporary storage.

Source and alias shadowing retain the resolved alias binding. Constant
sources, invalid index types, and mismatched widths are rejected during
validation, including skipped loops; runtime bounds and duplicate checks run
only on reached paths. Singleton index sets retain register semantics. The
existing runtime index-set assignment backend is reused for fixed-width RHS
expressions. Bitwise and shift compound assignments were subsequently
addressed below; measurement destinations are addressed in #887 below. RHS
expressions with variable-length runtime ranges remain outside this subset.

## Runtime index-set alias bitwise compounds (#883)

The `&=`, `|=`, and `^=` operators reuse the mapped destination capture and
duplicate checks used for plain assignment. Snapshot the selected original
source bits after destination checks and before evaluating the matching-width
RHS. Bind that snapshot to the implicit left-hand read so the destination
indices are not evaluated again. Explicit RHS reads retain their own captures
and see the original source values because writes occur only after the result
has been computed and copied.

Preserve temporary ownership and expression state on success and failure.
Check singleton sources, reordered and repeated aliases, negative and UINT
indices, overlapping operands, skipped paths, nested and loop-local aliases,
and source-name shadowing. Shift compounds and measurement destinations are
addressed below; variable-length runtime-range RHS expressions remain
separate work.

## Runtime index-set alias shift compounds (#885)

The `<<=` and `>>=` operators use the same destination capture, mapped
duplicate checks, and original-bit snapshot as the bitwise compounds. The
implicit left-hand read uses that snapshot without recapturing indices. Only
after destination validation and snapshotting does the converter evaluate the
scalar shift count. The existing register-shift backend produces a result at
the selection width, which is fully computed before any destination write.

Follow the converter's existing count policy: `INT` and `UINT` counts are
accepted, negative signed counts fail when reached, and counts at least the
selection width produce zero. Test both directions and count boundaries,
repeated mappings, overlapping count reads, singleton sources, skipped paths,
shadowing, loop-local aliases, and cleanup. Measurement destinations are
addressed below; variable-length runtime-range RHS expressions remain separate
work.

## Runtime index-set alias measurement destinations (#887)

Both measurement syntaxes reuse the static alias mapping and runtime index-set
destination capture. Validate the target's mutability and index types and the
static qubit source's register shape and width, including in skipped bodies.
Capture and normalize each destination index against the alias width, map it
to the original register, and check mapped positions for duplicates before
any measurement. Keep captured positions reserved throughout measurement and
writeback. Each `M` is followed by a copy of `:OUTCOME` to private storage;
write those snapshots in selection order only after all measurements finish.

Test duplicate mappings, negative and checked UINT indices, singleton
registers, repeated source qubits, bounds failures, skipped measurements,
loop-local and nested aliases, shadowing, outcome ordering, entangled-state
correlations, output budgets, and temporary cleanup. Runtime alias range
iteration is addressed below; runtime qubit selectors and other runtime alias
range consumers remain separate work.

## Runtime alias range iteration (#889)

Resolve the static alias mapping before binding the iterator. Capture the
runtime range in textual operand order using the alias width, preserving the
existing inclusive progression and negative-index normalization rules. The
position table is bounded by twice the alias width and the configured storage
limit. After the entire range has passed its checks, map its entries through
the alias into original register positions before the first loop visit.
Repeated mapped positions are retained.

Reuse the existing scalar-bit loop to read mutable source bits on every
visit, or to read a constant source. Captured positions remain unchanged if
the body modifies the range operands, while later visits observe mutations to
the original bit register. Validate skipped bodies without evaluating runtime
bounds. Test source and alias shadowing, nested and loop-local aliases,
nonunit and descending ranges, invalid bounds and zero steps, capacity limits,
loop transfers, and temporary cleanup. Whole-register copies are addressed
below; other alias range assignment forms, casts, and measurement remain
separate work.

## Runtime alias range to whole-register copy (#891)

For a plain assignment to a whole named mutable bit register, capture source
range operands in textual order and validate the progression against the alias
width. Bound the position and source-snapshot buffers by the destination
width, and assert that the captured count matches that width before reading
selected bits. Map each alias-relative position to the original register as
its bit is copied into the snapshot; retain order and repeated mappings.
Write the snapshot only after all selected bits have been read, preserving
overlapping copies.

Resolve mutable and constant alias sources in their declaration scope, even
when their original names are shadowed. Validate source and destination
visibility, types, and supported syntax in skipped bodies without evaluating
the bounds. Test reverse and nonunit ranges, repeated mappings, singleton and
wide aliases, invalid bounds and counts, overlap, loop-local aliases,
shadowing, output limits, and temporary cleanup. Selected or variable-length
destinations, initializers, nested register expressions, and compound
assignments remain separate work.
