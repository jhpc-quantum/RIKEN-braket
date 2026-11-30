# Investigation: OpenQASM `negctrl(n)` semantics

Investigation for [#664](https://github.com/jhpc-quantum/RIKEN-braket/issues/664).
This is a working record; it does not decide or change converter semantics.

## Stage 1: specification and upstream evidence

Checked on 2026-11-30:

- [OpenQASM 3.0 gate modifiers](https://openqasm.com/versions/3.0/language/gates.html#control-modifiers),
  [3.1 gate modifiers](https://openqasm.com/versions/3.1/language/gates.html#control-modifiers),
  and the [live specification](https://openqasm.com/language/gates.html#control-modifiers)
  give the same single-negative-control description and the same multi-control
  formula relevant here. The live page can change independently of the
  versioned pages.
- The prose describes `negctrl` as negative-polarity control: a single control
  activates on zero. Both `ctrl` and `negctrl` take an optional positive,
  compile-time integer count, with default one. The added control arguments
  are prepended to the gate's quantum arguments. The pages include examples of
  grouped and repeated modifiers, but do not show their basis-state action or
  explicitly state whether `negctrl(2) @ U` equals `negctrl @ negctrl @ U`.
- For a group of `n` negative controls, the displayed formula uses the
  activation exponent `1 - c_1*c_2*...*c_n`. Read literally, for `n = 2`
  this activates `U` unless both controls are one. Applying the single-control
  definition twice instead activates `U` only when both controls are zero.
  Both readings agree when `n = 1`.

| Controls | Literal grouped formula `1 - c1*c2` | Two separate negative controls `(1-c1)*(1-c2)` |
| --- | --- | --- |
| `00` | Apply `U` | Apply `U` |
| `01` | Apply `U` | Identity |
| `10` | Apply `U` | Identity |
| `11` | Identity | Identity |

The table follows from the published formulas; it is not an observation of a
reference implementation. The prose's description of negative polarity may
suggest individual zero controls, but it does not explicitly resolve the
grouped-versus-repeated question. We should not assume the equation is a typo
or that the two forms are intended to be equivalent without further evidence.

### History and discussions

- The multi-control formula and the negative-polarity description were present
  in the gate-modifier changes merged in [OpenQASM PR #203](https://github.com/openqasm/openqasm/pull/203)
  on 2021-06-22. Its grammar test checks parsing, not the controlled gate's
  action. [OpenQASM issue #219](https://github.com/openqasm/openqasm/issues/219)
  concerns adding `negctrl` to the grammar and was closed as a duplicate of
  that PR; it does not resolve the group activation rule.
- [OpenQASM issue #320](https://github.com/openqasm/openqasm/issues/320)
  and [PR #325](https://github.com/openqasm/openqasm/pull/325) discuss control
  argument counts, broadcasting, and examples. The PR clarified that material
  and changed examples, but its diff did not change the multi-control formula.
  The discussion does not establish which activation rule is intended.
- A GitHub issue search for `negctrl` in the OpenQASM repository found no
  discussion specifically resolving this formula. Search results are not proof
  that no such clarification exists.

## Stage 2: observed behavior

The reproducible script
[`qasm2qcx_negctrl_semantics_numerical.py`](qasm2qcx_negctrl_semantics_numerical.py)
prepares each two-control basis state with the target initially zero, applies
`x` with either `negctrl(2)` or `negctrl @ negctrl`, and reads the final target.
Control labels below are in source operand order: `q[0]`, then `q[1]`.

| Controls | Grouped: converter + bra | Repeated: converter + bra | Grouped: Qiskit | Repeated: Qiskit |
| --- | --- | --- | --- | --- |
| `00` | `1` | `1` | `1` | `1` |
| `01` | `0` | `0` | `0` | `0` |
| `10` | `0` | `0` | `0` | `0` |
| `11` | `0` | `0` | `0` | `0` |

For both forms, the converter emitted `C2X 0#0 1#0 2`. The eight basis-state
checks were executed independently through converter-generated QCX on `bra`
and through Qiskit's OpenQASM 3 importer and statevector simulator. Both
implementations exhibited the all-zero behavior in these cases. This is
implementation evidence, not a determination of the normative interpretation.
These checks characterize `x` activation; they do not independently test
relative phase or all combinations of modifiers.

The run used Python 3.10.12, `openqasm3` 1.0.1, Qiskit 2.4.1,
`qiskit-qasm3-import` 0.6.0, and `typing_extensions` 4.16.0. The converter
file SHA-256 was
`60b9b2ba9e2b5bef3cd6a8060474e7af53faa9fa7617978cc9380f6f644d9996`;
the tested `bra` binary SHA-256 was
`201560dcc1388431b4762877c08f7623a1669712d7ca5f296b2b1ffd0c3289ea`.

For this run Qiskit 2.4.1 and `openqasm3` 1.0.1 were already installed. The
importer and newer `typing_extensions` were installed under `/tmp` without
changing the project environment:

```console
python3 -m pip install --target /tmp/qasm-negctrl-reference --no-deps 'typing_extensions==4.16.0' 'qiskit-qasm3-import==0.6.0'
OMP_NUM_THREADS=1 PYTHONPATH=/tmp/qasm-negctrl-reference python3 bra/test/qasm2qcx_negctrl_semantics_numerical.py --bra bra/bin/bra --qiskit
```

Without `--qiskit`, the script needs only the converter dependencies and
`bra`. The pinned [Qiskit importer source](https://github.com/Qiskit/qiskit-qasm3-import/blob/v0.6.0/src/qiskit_qasm3_import/converter.py#L267-L276)
also selects control state zero for a `negctrl` group, consistent with the
observed result.

## Stage 3: impact and lowering assessment

This assessment is based on `master` commit
[`09623788afc55a5cd2e0f3baaacea961083e748b`](https://github.com/jhpc-quantum/RIKEN-braket/commit/09623788afc55a5cd2e0f3baaacea961083e748b).

### Current converter paths

- In [`qasm2qcx.py`](../qcx/qasm2qcx.py), `__control_modifiers` records a
  polarity and count for each modifier group. `__condition_qubits` then maps
  each negative-control operand to a QCX `#0` condition. All conditions on a
  QCX controlled gate must hold, so a group of two negative controls means
  `00`, consistent with the Stage 2 observation.
- This representation feeds ordinary built-in and standard-library gates,
  parameterized and powered gates, `gphase`, and certified diagonal powers.
  The current certified path rejects an **inner** `negctrl(n)` with `n > 1`;
  an outer group continues to use the existing all-zero behavior.
- User-defined gate expansion also flattens groups into individual
  `(polarity, qubit)` controls and reconstructs individual modifier nodes.
  If a grouped `negctrl(n)` has semantics different from repeated `negctrl`,
  retaining group boundaries through nested expansion would be necessary.
  A local conversion of `gate pair a { s a; t a; }` produced the same
  `C2S 0#0 1#0 2` and `C2T 0#0 1#0 2` instructions for grouped and repeated
  negative controls. `ctrl @ negctrl(2) @ gphase(0.5) q[0],q[1],q[2]`
  produced `C2U1 0 1#0 2#0 0.5`. These are conversion observations; their
  basis-state execution was not separately measured in Stage 3.
- [`test_qasm2qcx.py`](test_qasm2qcx.py) asserts QCX forms such as
  `C2X 4#0 0#0 2`. The existing
  [`qasm2qcx_negative_control_numerical.py`](qasm2qcx_negative_control_numerical.py)
  tests a `negctrl(2)` profile against two zero-valued conditions for gates
  and global phase. The converter documentation also states the all-zero
  convention. A semantic change would require revisiting these expectations,
  including wrapper, power, broadcasting, and certified-path tests.

### Compatibility implications

If the literal formula is adopted, `negctrl(2) @ U` changes behavior for
control states `01` and `10`, including on programs already accepted by the
converter. A chain of two individual `negctrl` modifiers would still activate
only on `00` when interpreted as two nested single-control operations. Thus
grouping would become semantically significant; silently flattening groups
would be incorrect. Relative phases are observable when a control is in
superposition, so comparing output probabilities alone is insufficient.

If the all-zero interpretation is confirmed, the existing converter behavior
and tests can remain. A follow-up could consider accepting inner grouped
negative controls in the certified path. If the ambiguity cannot be resolved,
keeping the current behavior for already-supported paths and explicitly
documenting the discrepancy is an option; rejecting existing grouped calls
would itself be a compatibility change.

### Candidate QCX strategy for the literal formula

For one negative-control group, let `A` mean that all its control bits are one,
and let `O` represent any other independent controls. The literal formula
activates `U` when `O` holds and `A` does not. A possible unitary decomposition
is:

1. Apply `U` conditioned on `O` (unconditionally if `O` is empty).
2. Apply `U†` conditioned on `O` and `A`.

Both operations must represent the **complete** gate, including global phase.
The second cancels the first exactly in the excluded all-one block; other
blocks get the required operation. For controlled global phase, the analogous
unconditional or otherwise-conditioned phase and its inverse must both be
preserved. Existing QCX controls express conjunctions of per-wire conditions;
the group-complement condition cannot be represented by one such conjunction
in general.

Several grouped negative modifiers form an intersection of such group
conditions. An inclusion-exclusion expansion is a possible approach, but can
require up to `2^g` terms for `g` groups. Any implementation would need explicit
work/output limits, exact treatment of modifier ordering and powered operations,
and numerical phase-sensitive validation. This is an architectural sketch,
not a claim that every existing converter path already supports the necessary
inverse and conditioned form. We have not established that changing `bra` or
`ket` is required; a QCX decomposition may suffice for some or all supported
cases, subject to that audit.

## Stage 4: recommendation

Seek clarification from the OpenQASM maintainers before deciding whether to
change the converter's treatment of grouped `negctrl(n)`. The published
multi-control formula is explicit, while the negative-polarity prose and the
observed behavior of two implementations motivate the question. The observed
agreement does not override the published formula or establish conformance.

Pending clarification, retain the converter's existing behavior for already
supported programs and retain the explicit rejection of inner `negctrl(n)`
with `n > 1` on the certified diagonal path. Do not silently generalize that
restriction to existing paths: rejecting them would also affect compatibility.
If the formula is confirmed, assess a separate implementation issue covering
group boundaries, phase-preserving QCX lowering, resource bounds, migration,
and affected tests. If individual zero controls are confirmed, a separate
issue can consider enabling the currently rejected certified-path subset.

The following is a **draft for review**, not a submitted upstream message:

### Draft upstream question: activation semantics of `negctrl(n)`

The [control modifier section](https://openqasm.com/versions/3.0/language/gates.html#control-modifiers)
describes negative-polarity controls and gives the multi-control negative
activation exponent as `1 - c1*c2*...*cn`. Could you clarify the intended
behavior for `negctrl(n)` when `n > 1`, and whether it should be equivalent
to nesting `n` single-control `negctrl` modifiers?

For example, with target `q[2]` initially zero:

```qasm
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
negctrl(2) @ x q[0], q[1], q[2];
```

Reading the displayed formula literally, the target flips for control states
`00`, `01`, and `10`. Interpreting the group as two individual zero-controls
would flip it only for `00`, as would `negctrl @ negctrl @ x`. Which behavior
is intended? Is the same interpretation intended for the 3.0 and 3.1
specifications? If an existing clarification or conformance test settles this,
a reference would be appreciated.

In local basis-state experiments, RIKEN-braket's converter plus `bra` and
Qiskit 2.4.1 with `qiskit-qasm3-import` 0.6.0 both flipped only for `00` in
the grouped and repeated cases. These implementation observations are offered
as context, not as evidence that the specification must take either meaning.
