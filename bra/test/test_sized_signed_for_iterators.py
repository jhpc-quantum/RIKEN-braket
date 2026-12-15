"""Conservative constant sized signed loop iterators (#822)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class SizedSignedForIteratorTests(unittest.TestCase):
    def test_explicit_set_source_widths_must_be_losslessly_promotable(self):
        for source in ('uint[7] u=1; for int[8] i in {u} {}',
                       'int[4] x=-1; for int[8] i in {x} {}',
                       'for int[8] i in {uint[7](1),int[8](-1)} {}',
                       'int x=1; for int[8] i in {x} {}'):
            with self.subTest(source=source):
                convert('OPENQASM 3; ' + source)
        for source in ('uint[8] u=1; for int[8] i in {u} {}',
                       'uint[16] u=1; for int[8] i in {u} {}',
                       'int[16] x=1; for int[8] i in {x} {}',
                       'for int[8] i in {uint[16](1)} {}',
                       'for int[8] i in {int[16](1)} {}',
                       'array[int[16],1] a={1}; for int[8] i in {a[0]} {}',
                       'uint u=1; for int[8] i in {u} {}'):
            with self.subTest(source=source), self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
                convert('OPENQASM 3; ' + source)

    def test_invalid_explicit_set_widths_are_checked_in_empty_outer_loops(self):
        with self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
            convert('OPENQASM 3; int[16] x=1; '
                    'for int outer in [1:0] {for int[8] i in {x} {}}')

    def test_constant_ranges_and_sets(self):
        for source in ('int r=0; for int[8] i in [-128:127] {r+=i;}',
                       'int r=0; for int[8] i in [3:-1:-3] {r+=i;}',
                       'int r=0; for int[8] i in {127,-128,0} {r+=i;}',
                       'int r=0; for int[1] i in {-1,0} {r+=i;}',
                       'int r=0; for int[8] i in [5:3] {r+=i;}'):
            with self.subTest(source=source):
                self.assertTrue(convert('OPENQASM 3; ' + source))

    def test_out_of_range_values_are_rejected_before_expansion(self):
        for values in ('[127:128]', '[-129:-128]', '{0,128}', '{-129}', '{1}'):
            width = 1 if values == '{1}' else 8
            with self.subTest(values=values), self.assertRaisesRegex(
                    qasm2qcx.InvalidLoopRangeException, 'outside the sized signed iterator range'):
                convert(f'OPENQASM 3; int r=0; for int[{width}] i in {values} {{r+=i;}}')

    def test_narrowing_collection_sources_remain_unsupported(self):
        programs = ('array[int[16],1] a={1}; for int[8] i in a {}',
                    'array[int,1] a={1}; for int[8] i in a {}',
                    'array[int[16],2] a={1,2}; for int[8] i in a[0:1] {}',
                    'array[int[16],2] a={1,2}; int j=0; for int[8] i in a[j:1] {}')
        for source in programs:
            with self.subTest(source=source), self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
                convert('OPENQASM 3; ' + source)

    def test_nested_loops_read_only_and_shadowing(self):
        convert('OPENQASM 3; int i=7; int r=0; for int[8] i in [0:2] '
                '{for int[8] j in [i:i] {r+=j;}} r+=i;')
        with self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
            convert('OPENQASM 3; for int[8] i in [0:1] {i=0;}')

    def test_expanded_values_keep_narrow_signed_restrictions(self):
        for body in ('r=i<<1;', 'r=i+u;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
                convert('OPENQASM 3; uint[8] u=1; int r=0; for int[8] i in [0:1] {' + body + '}')
        convert('OPENQASM 3; int r=0; for int[8] i in [0:1] {r=i**2;}')

    def test_empty_loops_validate_narrow_restrictions(self):
        for body in ('r=i<<1;', 'r=i+u;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
                convert('OPENQASM 3; uint[8] u=1; int r=0; for int[8] i in [1:0] {' + body + '}')

    def test_nested_iterator_width_shadowing(self):
        convert('OPENQASM 3; uint[8] u=1; int r=0; '
                'for int[8] i in [0:1] {for int i in [0:1] {r=i+u;}}')
        with self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
            convert('OPENQASM 3; uint[8] u=1; int r=0; '
                    'for int i in [0:1] {for int[8] i in [1:0] {r=i+u;}}')

    def test_runtime_range_set_and_width_sensitive_cast(self):
        for source in ('int start=0; int r=0; for int[8] i in [start:3] {r+=i;}',
                       'int a=1; int r=0; for int[8] i in {0,a} {r+=i;}',
                       'int a=1; bit[8] b; for int[8] i in [a:3] {b=bit[8](i);}',
                       'bit[8] b; for int[8] i in [0:1] {b=bit[8](i);}',
                       'int[8] r=0; for int[8] i in [0:3] {r+=i;}'):
            with self.subTest(source=source):
                program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + source)
                converter = qasm2qcx.QASM2QCXConverter(program)
                converter.visit(program)
                self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_signed_array_and_slice_iteration(self):
        for source in ('array[int[8],2] a={-1,2}; int r=0; for int[8] i in a {r+=i;}',
                       'array[int[4],2] a={-1,2}; int r=0; for int[8] i in a {r+=i;}',
                       'array[int[8],2] a={-1,2}; int r=0; for int[8] i in a[0:1] {r+=i;}',
                       'array[int[8],2] a={-1,2}; int r=0; int j=0; '
                       'for int[8] i in a[j:1] {r+=i;}'):
            with self.subTest(source=source):
                program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + source)
                converter = qasm2qcx.QASM2QCXConverter(program)
                converter.visit(program)
                self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())


if __name__ == '__main__':
    unittest.main()
