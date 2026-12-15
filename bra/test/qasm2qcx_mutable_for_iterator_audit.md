# Mutable for iterators: Stage 1 audit

This audit supports #826 and records behavior without changing the converter.
The proposed initial scope is scalar signed integer iterators; other iterator
types and measurement targets require separate work.

## Specification evidence

OpenQASM [3.1 for-loop rules](https://openqasm.com/versions/3.1/language/classical.html#for-loops)
permit assignment to the body-scoped loop variable and state that it does not
alter the next value supplied by the iterable. Array iteration does not write
an iterator mutation back to the source element. The [3.0 scoping rules](https://openqasm.com/versions/3.0/language/scope.html#block-scope)
describe the iterator's per-body lifetime and shadowing. `break` and
`continue` affect control flow independently of the changed value.

## Current behavior

Probes reject ordinary and compound assignments to `int` iterators in
constant ranges, runtime ranges, runtime sets, and integer arrays. Sized
signed iterators and assignments inside `if(false)` are likewise rejected.
A nested local declaration that shadows the iterator can be assigned. A
read-only expanded iterator is accepted as a static qubit index, such as
`x q[i]`. These results characterize the current subset; the read-only
restriction is not a specification requirement.

`__validate_loop_body` rejects targets that resolve to active iterators.
Additional specialized paths reject iterator targets for particular bit and
register operations; those must not be removed broadly. Iterator scope and
shadowing are represented through `__loop_bindings` and local-scope handling.
`visit_Identifier` treats expanded iterator bindings as literals and runtime
bindings as lvalues referencing private QCX storage.

Expanded signed range and set loops currently bind each value as a Python
integer, with width metadata for narrow sized INT. Runtime range loops use a
captured native INT progression; narrow sized iterators already have separate
body-visible storage, while unsized/native iterators currently share progression
storage. Runtime-valued sets capture all elements before executing any body,
then copy the selected captured value to iterator storage. Array iteration
copies each live source element into iterator storage per visit. Static and
runtime slice paths have their own index capture and bounds handling.

## Design constraints

- For a written expanded iterator, allocate private INT storage and initialize
  it from the corresponding expanded value at every reached iteration. Reads
  before and after a write in that iteration must reflect the runtime storage;
  re-entry and the next iteration must initialize it again.
- Keep runtime range progression and captured set elements separate from the
  mutable binding. In particular, an unsized runtime range cannot use its
  progression storage directly as the assignable body value. Array iteration
  must not write an iterator assignment back to its source element.
- Route assignment and compound assignment through the same type and width
  conversion policy as corresponding local INT variables, including checked
  arithmetic, capture of the old value for self-reference, and cleanup on
  errors. Preserve the existing conservative representability checks when a
  sized iterator receives its next iterable value; do not conflate these with
  an explicit body assignment.
- Analyze writes using lexical bindings, not just identifier spelling: a
  nested local or nested loop can shadow the iterator, and assignments to an
  outer iterator from a nested scope or loop must resolve to the outer binding.
  Include writes in branches and skipped paths in structural analysis.
- A mutable binding cannot safely be treated as a compile-time literal for a
  static qubit selector, width, constant declaration, gate modifier, or other
  static-only consumer. A conservative first subset should reject such uses
  when that iterator is made mutable, even if a particular use precedes the
  write. Do not silently reuse its original unrolled value. More precise
  flow-sensitive analysis can be separate work.
- Preserve `break`/`continue` targets, source capture order, scope restoration,
  static type validation in skipped bodies, expansion limits, and temporary
  declaration hoisting. Empty loops must not fabricate an iterator value.

## Validation priorities

Test reads before and after ordinary and compound writes, reset between
iterations, nested loops and shadowing, signed width narrowing and overflow,
runtime range progression and captured sets, live array reads, `break`,
`continue`, skipped paths, and safe rejection of runtime-dependent static
qubit indices. Execute representative programs through bra and check that
temporary storage is released on successful and failed conversion.
