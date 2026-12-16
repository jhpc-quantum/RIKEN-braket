"""Mutable signed iterators in runtime ranges, sets, and arrays (#826)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class MutableRuntimeForIteratorTests(unittest.TestCase):
    def test_supported_forms_and_temporary_cleanup(self):
        sources = (
            'int start=0; int total=0; for int i in [start:2] {total+=i; i=10; total+=i;}',
            'int start=0; int total=0; for int[8] i in [start:2] {i+=127; total+=i;}',
            'int a=0; int total=0; for int i in {a,1} {i=10; total+=i;}',
            'array[int,2] a={1,2}; int total=0; for int i in a {total+=i; i=10;}',
            'array[int[8],2] a={1,2}; int total=0; for int[8] i in a {i+=127; total+=i;}',
            'array[int,2] a={1,2}; int first=0; for int i in a[first:1] {i=10;}',
        )
        for source in sources:
            with self.subTest(source=source):
                program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + source)
                converter = qasm2qcx.QASM2QCXConverter(program)
                converter.visit(program)
                self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_invalid_assignment_remains_rejected(self):
        for body in ('i=true;', 'i**=2;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; int start=0; for int i in [start:1] {' + body + '}')

    def test_nested_control_and_shadowed_iterators(self):
        bodies = ('if (i == 0) {i=3;} else {i+=1;}',
                  'while (i < 2) {i+=1;}',
                  'for int j in [0:1] {i+=j;}',
                  'for int i in [0:1] {i+=1;} i+=1;',
                  '{i+=1;}')
        for source in ('[0:1]', '[start:1]', '{start, 1}', 'a'):
            for body in bodies:
                with self.subTest(source=source, body=body):
                    convert('OPENQASM 3; int start=0; array[int,2] a={0,1}; '
                            f'for int i in {source} {{{body}}}')

    def test_mutable_shadowing_local_has_distinct_storage(self):
        lines = convert('OPENQASM 3; for int i in [0:1] {i=2; if (true) {int i=1; i=3;}}')
        self.assertTrue(any('QASM2QCX_LOCAL_' in line and ':= 3' in line for line in lines))

    def test_switch_and_unreachable_nested_assignments(self):
        convert('OPENQASM 3.1; for int i in [0:1] '
                '{switch (i) {case 0 {i=2;} default {i+=1;}}}')
        for body in ('if(false) {i=true;}', 'while(false) {i**=2;}'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; for int i in [1:0] {' + body + '}')

    def test_runtime_qubit_index_is_not_treated_as_constant(self):
        with self.assertRaises(qasm2qcx.QASM2QCXError):
            convert('OPENQASM 3; include "stdgates.inc"; qubit[2] q; int start=0; '
                    'for int i in [start:1] {i=1; x q[i];}')
        with self.assertRaises(qasm2qcx.QASM2QCXError):
            convert('OPENQASM 3; include "stdgates.inc"; qubit[2] q; '
                    'for int i in [0:1] {x q[i]; if (false) {i=1;}}')


if __name__ == '__main__':
    unittest.main()
