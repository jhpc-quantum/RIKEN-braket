# qasm2qcx angle test failures: baseline audit

The full `bra.test.test_qasm2qcx` run on this branch executes 3,712 tests and
reports 11 failing subtests across four test methods. Every failure is an
`assertRaises` expectation where conversion now succeeds. The current converter
documentation and later feature-specific tests describe these forms as
supported; execution semantics still need to be checked when replacing the
expectations.

| Failing subtests | Current coverage | Stage 2 action |
| --- | --- | --- |
| Six: `value &= result` and `value <<= 1` under empty `for`, false `if`, and false `while` wrappers in `AngleArrayLoopIntegrationTests` | `test_angle_iterator_bitwise_audit.py`, `test_angle_iterator_shift_audit.py`, and their numerical companions | Check these supported operations in all three skipped wrappers; retain negative checks for unsupported iterator uses. |
| Two: `phase &= result` and `phase <<= 1` in an empty outer loop in `AngleArrayLoopValidationTests` | The same iterator bitwise and shift audits | Check successful validation without executing the skipped body; retain the other rejection cases. |
| Two: `a[start:stop] = "0000"` and `a[start:stop] ^= "0000"` in `RuntimeAngleBitRangeLoopFoundationTests` | `test_runtime_angle_range_assignment_audit.py`, `test_runtime_angle_range_bitwise_audit.py`, and their numerical companions | Replace the obsolete rejection expectations with supported runtime-range destination checks; preserve the iterator-type and other invalid-context checks. |
| One: `a[0:3] = ~flags[start:stop]` in `RuntimeRangeStaticSelectionAssignmentLoweringTests` | `test_static_angle_selection_runtime_rhs_audit.py` and its numerical companion | Move this supported angle destination out of the negative list; retain the unsupported arithmetic compound cases. |

The user documentation lists the relevant numerical tests in its angle test
section. Stage 3 will run the relevant execution checks against bra. No
implementation defect has been confirmed by this classification alone.
