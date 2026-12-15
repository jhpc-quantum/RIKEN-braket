"""Sized signed integer power expressions (#820)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class SizedSignedPowerExpressionTests(unittest.TestCase):
    def test_compound_invalid_exponent_releases_temporaries(self):
        source = ('OPENQASM 3; array[int[8],1] a={2}; int i=0; '
                  'a[i]**=int[8]("1111");')
        program = qasm2qcx.openqasm3.parse(source)
        converter = qasm2qcx.QASM2QCXConverter(program)
        with self.assertRaises(qasm2qcx.QASM2QCXError):
            converter.visit(program)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_empty_loop_rejects_iterator_dependent_cast_width(self):
        source = ('OPENQASM 3; int[8] a=2; '
                  'for int n in [1:0] {a**=int[n](2);}')
        with self.assertRaises(qasm2qcx.InvalidDeclarationException):
            convert(source)

    def test_compound_scalar_and_array_targets_release_temporaries(self):
        prefix = 'int[8] a=3; array[int[8],2] v={2,3}; int i=0; '
        for body in ('a**=5;', 'a**=a;', 'v[i]**=v[1];', 'v[i]**=v[i];',
                     'if(false) {a**=a;}', 'for int j in [1:0] {v[i]**=2;}'):
            with self.subTest(body=body):
                program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + prefix + body)
                converter = qasm2qcx.QASM2QCXConverter(program)
                converter.visit(program)
                self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_compound_unsigned_and_invalid_operands_are_rejected(self):
        prefix = 'OPENQASM 3; int[8] a=2; array[int[8],1] v={2}; uint u=1; '
        for body in ('a**=u;', 'v[0]**=u;', 'a**=true;', 'v[0]**=missing;'):
            for wrapper in ('{}', 'if(false) {{ {} }}', 'for int i in [1:0] {{ {} }}'):
                with self.subTest(body=body, wrapper=wrapper), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + wrapper.format(body))

    def test_supported_expressions_and_temporary_cleanup(self):
        programs = (
            'int[8] a=2; int result=a**3;',
            'int[8] e=3; int result=2**e;',
            'array[int[8],2] a={2,3}; int i=0; int result=a[i]**a[1];',
            'int[8] a=2; int result=(a+1)**(a-1);',
            'int[8] a=2; int result=int[8](a)**3;',
            'array[int[8],1] a={2}; array[int[8],1] b={a[0]**3};',
            'int[8] a=2; int result=0; if(false) {result=a**3;}',
            'int[8] a=2; int result=0; for int i in [1:0] {result=a**3;}',
        )
        for source in programs:
            with self.subTest(source=source):
                program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + source)
                converter = qasm2qcx.QASM2QCXConverter(program)
                converter.visit(program)
                self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_mixed_and_invalid_operands_remain_rejected(self):
        prefix = 'OPENQASM 3; int[8] a=2; uint[8] u=3; bool b=true; int result=0; '
        for expression in ('a**u', 'u**a', 'a**b', 'a**missing'):
            for wrapper in ('{}', 'if(false) {{ {} }}', 'for int i in [1:0] {{ {} }}'):
                with self.subTest(expression=expression, wrapper=wrapper), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + wrapper.format('result=' + expression + ';'))

    def test_negative_constant_exponent_is_rejected(self):
        with self.assertRaises(qasm2qcx.InvalidPowerException):
            convert('OPENQASM 3; const int[8] A=2; const int R=A**-1;')


if __name__ == '__main__':
    unittest.main()
