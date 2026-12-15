"""Conservative constant sized signed loop iterators (#822)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class SizedSignedForIteratorTests(unittest.TestCase):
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

    def test_runtime_and_collection_sources_remain_unsupported(self):
        programs = ('int a=0; for int[8] i in [a:3] {}',
                    'int a=1; for int[8] i in {0,a} {}',
                    'array[int[8],1] a={1}; for int[8] i in a {}')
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


if __name__ == '__main__':
    unittest.main()
