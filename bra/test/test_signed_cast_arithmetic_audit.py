"""Baseline for conversions followed by signed arithmetic (#814)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class SignedCastArithmeticBaselineTests(unittest.TestCase):
    def test_cast_arithmetic_releases_all_temporaries(self):
        source = '''OPENQASM 3; bit[8] b="11111111"; array[int[8],2] a={-1,2};
            int i=0; int[8] x=int[8](b)+int[8](a[i]);
            a[i]+=int[8](x)*int[8](a[i]);'''
        program = qasm2qcx.openqasm3.parse(source)
        converter = qasm2qcx.QASM2QCXConverter(program)
        converter.visit(program)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_unknown_names_and_invalid_widths_rejected_in_empty_loop(self):
        for expression in ('int[8](missing)+1', 'int[ZERO](1)+1', 'int[8]("1111")+1'):
            with self.subTest(expression=expression), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; const int ZERO=0; int r=0; '
                        'for int i in [1:0] { r=' + expression + '; }')

    def test_sized_casts_in_signed_arithmetic(self):
        programs = (
            'int x=int[8](128)+1;',
            'float f=2.5; int x=int[8](f)+1;',
            'uint[8] u=255; int x=int[8](u)+1;',
            'bit[8] b="11111111"; int x=int[8](b)+1;',
            'array[int[8],1] a={-1}; int i=0; int x=int[8](a[i])+1;',
            'int[8] a=1; int x=-int[8](a); int y=2*(int[8](a)+1);',
            'const int[8] a=1; const int x=int[8](a)+1;',
            'int[8] a=1; a+=int[8](2);',
        )
        for source in programs:
            with self.subTest(source=source):
                self.assertTrue(convert('OPENQASM 3; ' + source))

    def test_invalid_casts_remain_invalid_even_in_skipped_branch(self):
        for expression in ('int[8]("1111")+1', 'int[8](unknown)+1',
                           'int[ZERO](1)+1'):
            with self.subTest(expression=expression), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; const int ZERO=0; int x=0; if(false) { x=' + expression + '; }')

    def test_separate_cast_and_arithmetic_are_accepted(self):
        programs = (
            'int[8] value=int[8](128); int result=value+1;',
            'bit[8] bits="11111111"; int[8] value=int[8](bits); int result=value+1;',
            'uint[8] u=255; int[8] value=int[8](u); int result=-value;',
            'array[int[8], 1] a={-1}; int[8] value=int[8](a[0]); value+=1;',
        )
        for source in programs:
            with self.subTest(source=source):
                self.assertTrue(convert('OPENQASM 3; ' + source))


if __name__ == '__main__':
    unittest.main()
