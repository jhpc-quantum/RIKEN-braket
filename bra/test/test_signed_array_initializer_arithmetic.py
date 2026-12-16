"""Signed array reads in initializer arithmetic (#816)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class SignedArrayInitializerArithmeticTests(unittest.TestCase):
    def test_supported_initializer_expressions_and_temporary_cleanup(self):
        programs = (
            'array[int[8],2] a={1,2}; array[int[8],2] b={a[0]+1,a[1]};',
            'array[int[8],2] a={-128,3}; int i=-1; '
            'array[int[16],2] b={-a[i], int[8](a[0])+a[i]*2};',
            'array[int[8],2] a={127,a[0]+1};',
            'array[int[8],1] a={1}; array[int[8],1] b={int[8](a[0])+1};',
        )
        for source in programs:
            with self.subTest(source=source):
                program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + source)
                converter = qasm2qcx.QASM2QCXConverter(program)
                converter.visit(program)
                self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_unsupported_operands_and_static_bounds_remain_rejected(self):
        prefix = 'OPENQASM 3; array[int[8],1] a={1}; uint u=1; '
        for expression in ('a[0]+u', 'a[1]+1', 'a[true]+1'):
            with self.subTest(expression=expression), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + 'array[int[8],1] b={' + expression + '};')

    def test_sized_array_exponentiation_initializer(self):
        convert('OPENQASM 3; array[int[8],1] a={1}; array[int[8],1] b={a[0]**2};')

    def test_initializer_element_count_and_undefined_names_are_checked(self):
        prefix = 'OPENQASM 3; array[int[8],1] a={1}; '
        for declaration in ('array[int[8],2] b={a[0]+1};',
                            'array[int[8],1] b={a[0]+missing};',
                            'array[int[8],1] b={a[-2]+1};'):
            with self.subTest(declaration=declaration), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + declaration)

    def test_compound_initializer_failure_releases_temporaries(self):
        program = qasm2qcx.openqasm3.parse(
            'OPENQASM 3; array[int[8],1] a={1}; int i=0; '
            'array[int[8],1] b={a[i]+int[8]("0001")};')
        converter = qasm2qcx.QASM2QCXConverter(program)
        with self.assertRaises(qasm2qcx.QASM2QCXError):
            converter.visit(program)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())


if __name__ == '__main__':
    unittest.main()
