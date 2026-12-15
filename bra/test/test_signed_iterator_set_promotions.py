"""Type-based checks for narrow signed iterator set elements (#824)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class SignedIteratorSetPromotionTests(unittest.TestCase):
    def test_admitted_literal_direct_and_explicit_cast_forms(self):
        prefix = ('OPENQASM 3; int[16] wide=1; int raw=1; int[8] small=1; '
                  'uint[7] u=1; array[int,1] values={1}; int total=0; ')
        for element in ('1', '-1', '1+2*3', 'raw', 'values[0]', 'small',
                        'int[8](wide+0)', 'u', 'u+uint[7](0)'):
            with self.subTest(element=element):
                convert(prefix + f'for int[8] i in {{{element}}} {{total+=i;}}')

    def test_signed_arithmetic_and_unsupported_casts_are_rejected(self):
        prefix = ('OPENQASM 3; int[16] wide=1; int[8] small=1; int raw=1; '
                  'int total=0; ')
        for element in ('wide+0', '-wide', 'small+0', 'raw+0', 'int(1)', 'wide*small'):
            for wrapper in ('{}', 'if(false) {{ {} }}', 'for int j in [1:0] {{ {} }}'):
                with self.subTest(element=element, wrapper=wrapper), self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
                    convert(prefix + wrapper.format(f'for int[8] i in {{{element}}} {{total+=i;}}'))

    def test_explicit_widths_and_native_iterator_remain_distinct(self):
        prefix = 'OPENQASM 3; int[16] wide=1; uint[8] u=1; int total=0; '
        for element in ('wide', 'uint[8](u)'):
            with self.subTest(element=element), self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
                convert(prefix + f'for int[8] i in {{{element}}} {{total+=i;}}')
        convert(prefix + 'for int i in {wide+0} {total+=i;}')

    def test_invalid_literal_expressions_do_not_execute_on_skipped_paths(self):
        # Constant set expressions retain existing validation, even if their
        # surrounding branch does not execute.
        with self.assertRaises(qasm2qcx.QASM2QCXError):
            convert('OPENQASM 3; if(false) {for int[8] i in {1/0} {}}')


if __name__ == '__main__':
    unittest.main()
