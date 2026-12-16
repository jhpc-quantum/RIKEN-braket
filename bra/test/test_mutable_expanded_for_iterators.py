"""Mutable signed iterators in straight-line expanded loops (#826)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class MutableExpandedForIteratorTests(unittest.TestCase):
    def test_supported_assignments_and_cleanup(self):
        cases = ('int total=0; for int i in [0:2] {total+=i; i=10; total+=i;}',
                 'int total=0; for int[8] i in {0,1} {i+=127; i+=1; total+=i;}',
                 'int total=0; for int i in [0:2] {i=i+1; total+=i; continue;}',
                 'int i=7; for int i in [0:1] {i=2;}')
        for source in cases:
            with self.subTest(source=source):
                program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + source)
                converter = qasm2qcx.QASM2QCXConverter(program)
                converter.visit(program)
                self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_static_qubit_indices_do_not_use_stale_iterator_values(self):
        prefix = 'OPENQASM 3; include "stdgates.inc"; qubit[2] q; '
        convert(prefix + 'for int i in [0:1] {x q[i];}')
        for body in ('x q[i]; i=1;', 'i=1; x q[i];'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + 'for int i in [0:1] {' + body + '}')

    def test_nested_control_and_runtime_loops_remain_rejected(self):
        for source in ('for int i in [0:1] {i=1; if(true) {i=0;}}',
                       'int start=0; for int i in [start:1] {i=0;}',
                       'for int i in [0:1] {if(true) {i=0;}}'):
            with self.subTest(source=source), self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
                convert('OPENQASM 3; ' + source)

    def test_iterator_assignments_validate_types_even_for_empty_loops(self):
        for body in ('i=true;', 'i**=2;', 'i=missing;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; for int i in [1:0] {' + body + '}')


if __name__ == '__main__':
    unittest.main()
