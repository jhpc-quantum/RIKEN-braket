# MPI page-qubit validation assessment

Issue #775 concerns MPI-enabled bra's validation before state construction.
`bra/src/bra.cpp` obtains `--page-qubits` as an unsigned integer and subtracts
it from the interpreter's unsigned local-qubit count before comparing the
result with the largest number of operated qubits. When the page count exceeds
the local count, that subtraction wraps and an invalid configuration passes.
The shared check runs before either the simple or unit MPI state is constructed.

## Required boundaries

- A page count of zero selects the non-paged state in both state factories. It
  must remain valid when the circuit otherwise meets the existing gate-width
  requirements, including a zero-qubit circuit with no gates.
- A positive page count selects a paged state. Its ket constructors require
  `num_local_qubits > num_page_qubits`, even when no quantum gate is present.
  A count equal to or greater than the local count must therefore be rejected
  before state construction and before any unsigned subtraction or page shift.
- Once the page count is valid, retain the existing gate-width constraint:
  the largest operated-qubit count must not exceed the number of non-page
  local qubits. The current diagnostic says “less than” even though equality
  is accepted; a revised diagnostic should accurately describe the boundary.
- This validation applies to simple and unit MPI modes. Non-MPI builds do not
  accept the page-qubit option and must remain unaffected.

## Observations with a fresh MPI release build

With one local qubit and `H 0`, page count 0 produces both amplitudes 0.707107;
count 1 is rejected by the gate-width check; count 2 wraps the subtraction and
incorrectly succeeds with amplitudes 1 and 0. Three local qubits with two page
qubits correctly produce the Hadamard state. A circuit with two local qubits,
two page qubits, and no gates currently passes the gate-width check, despite
violating the paged constructor's invariant. A zero-qubit circuit with zero
page qubits succeeds; zero local qubits with two page qubits also currently
passes the faulty validation.

The converter numerical documentation already recommends `--page-qubits 0`
for MPI runs of small circuits. Existing numerical drivers that run classical
zero-qubit programs against MPI bra may need that option or an explicit
launcher when the invalid default configuration becomes an error.

## Regression coverage

Use fresh MPI builds and exercise valid non-paged and paged states, the exact
gate-width boundary, a gate that exceeds that boundary, equal and greater page
counts with and without gates, and zero-qubit classical-only input. Check both
simple and unit modes and, where practical, multiple ranks. Verify nonzero
exit status and a clear root-rank diagnostic for invalid configurations;
verify Hadamard amplitudes for valid configurations. No default behavior or
automatic page-count adjustment is implied by this assessment.
