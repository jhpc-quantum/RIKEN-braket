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

## Remaining investigation

Stage 3 will assess affected converter paths, compatibility, and possible QCX
lowerings. Stage 4 will record a recommendation; upstream clarification may be
needed before choosing a semantic change.
