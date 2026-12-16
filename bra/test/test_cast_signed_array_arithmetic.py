"""Casts of sized signed-array arithmetic (#818)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class CastSignedArrayArithmeticTests(unittest.TestCase):
    def test_invalid_inner_cast_releases_temporaries(self):
        program = qasm2qcx.openqasm3.parse('OPENQASM 3; array[int[8],1] a={1}; '
            'int i=0; int x=int[8](a[i]+int[8]("1111"));')
        converter = qasm2qcx.QASM2QCXConverter(program)
        with self.assertRaises(qasm2qcx.QASM2QCXError):
            converter.visit(program)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_cast_width_validation_and_captured_array_width(self):
        convert('OPENQASM 3; const int N=8; array[int[N],1] a={1}; int x=0; '
                'for int N in [1:0] {x=int[8](a[0]+1);}')
        for body in ('x=int[N](a[0]+1);', 'x=int[ZERO](a[0]+1);'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; const int ZERO=0; array[int[8],1] a={1}; int x=0; '
                        'for int N in [1:0] {' + body + '}')

    def test_supported_contexts_release_temporaries(self):
        prefix = 'array[int[8],2] a={127,-1}; int i=0; int[8] x=0; '
        for body in ('x=int[8](a[i]+1);', 'x=int[8](int[8](a[i]+1));',
                     'x=int[8](a[i]+1)+1;', 'a[i]=int[8](a[i]+1);',
                     'array[int[8],1] b={int[8](a[i]+1)};',
                     'if(false) {x=int[8](a[i]+1);}',
                     'for int k in [1:0] {x=int[8](a[i]+1);}'):
            with self.subTest(body=body):
                program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + prefix + body)
                converter = qasm2qcx.QASM2QCXConverter(program)
                converter.visit(program)
                self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_unsupported_and_invalid_nested_operands_are_rejected(self):
        prefix = 'OPENQASM 3; array[int[8],1] a={1}; uint[8] u=1; int[8] x=0; '
        for expression in ('int[8](a[0]+u)', 'int[8](int[8](a[0]+u))',
                           'int[8](a[1]+1)',
                           'int[8](a[true]+1)'):
            for wrapper in ('{}', 'if(false) {{ {} }}', 'for int k in [1:0] {{ {} }}'):
                if expression == 'int[8](a[1]+1)' and wrapper.startswith('for '):
                    # Existing empty expanded loops do not evaluate static indices.
                    continue
                with self.subTest(expression=expression, wrapper=wrapper), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + wrapper.format('x=' + expression + ';'))

    def test_sized_array_exponentiation_inside_cast(self):
        convert('OPENQASM 3; array[int[8],1] a={1}; int[8] x=0; x=int[8](a[0]**2);')


if __name__ == '__main__':
    unittest.main()
