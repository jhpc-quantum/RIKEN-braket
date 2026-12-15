"""Type-based checks for narrow signed iterator set elements (#824)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class SignedIteratorSetPromotionTests(unittest.TestCase):
    def test_width_boundaries_and_literal_constant_errors(self):
        convert('OPENQASM 3; for int[1] i in {-1,0,int[1](-1)} {}')
        with self.assertRaises(qasm2qcx.InvalidLoopRangeException):
            convert('OPENQASM 3; for int[1] i in {1} {}')
        with self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
            convert('OPENQASM 3; uint[1] u=0; for int[1] i in {u} {}')
        with self.assertRaises(qasm2qcx.QASM2QCXError):
            convert('OPENQASM 3; for int[8] i in {1/0} {}')

    def test_iterator_shadowing_uses_captured_width(self):
        convert('OPENQASM 3; int[16] i=1; int total=0; '
                'for int[8] i in [0:1] {for int[8] j in {i} {total+=j;}}')
        with self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
            convert('OPENQASM 3; int total=0; '
                    'for int[16] i in [0:1] {for int[8] j in {i} {total+=j;}}')

    def test_nested_array_index_does_not_hide_source_width(self):
        prefix = 'OPENQASM 3; array[int[8],1] idx={0}; '
        convert(prefix + 'array[int[8],1] a={1}; for int[8] i in {a[idx[0]]} {}')
        for wrapper in ('{}', 'if(false) {{ {} }}', 'for int outer in [1:0] {{ {} }}'):
            with self.subTest(wrapper=wrapper), self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
                convert(prefix + 'array[int[16],1] a={1}; '
                        + wrapper.format('for int[8] i in {a[idx[0]]} {}'))

    def test_validation_failure_releases_temporaries(self):
        program = qasm2qcx.openqasm3.parse(
            'OPENQASM 3; int[8] a=1; int[8] b=2; '
            'for int[8] i in {int[8](a),int[8](a+b)} {}')
        converter = qasm2qcx.QASM2QCXConverter(program)
        loop = program.statements[-1]
        loop.set_declaration.values[1] = loop.set_declaration.values[1].argument
        with self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
            converter.visit(program)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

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
