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

## Remaining investigation

Stage 2 will characterize actual converter behavior and, where practical,
reference implementation behavior with pinned versions and basis-state tests.
Stage 3 will assess affected converter paths, compatibility, and possible QCX
lowerings. Stage 4 will record a recommendation; upstream clarification may be
needed before choosing a semantic change.
