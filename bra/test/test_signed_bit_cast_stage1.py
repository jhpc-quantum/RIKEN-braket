"""Baseline checks for the existing explicit UINT conversion bridge."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class SignedBitCastBridgeTests(unittest.TestCase):
    def test_constant_folding_and_runtime_control_flow(self):
        for source in (
                'const int[8] x=int[8]("10000000"); const bit[8] b=bit[8](x); bit[8] out=b;',
                'bit[8] b="11111111"; int[8] x=0; if (false) { x=int[8](b); }',
                'int[8] x=-1; bit[8] b="00000000"; while (false) { b=bit[8](x); }',
                'int[8] x=-1; bit[8] b=bit[8](x); int[8] y=int[8](b);'):
            with self.subTest(source=source):
                self.assertTrue(convert('OPENQASM 3; ' + source))

    def test_invalid_signed_cast_widths_fail_in_skipped_paths(self):
        for statement in ('x=int[8](b);', 'b=bit[4](x);'):
            with self.subTest(statement=statement), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; bit[4] b="1111"; int[8] x=0; if (false) { ' + statement + ' }')

    def test_direct_bit_cast_matches_explicit_bridge(self):
        for declaration, operand in (
                ('int[8] x=-128;', 'x'),
                ('const int[8] x=-1;', 'x'),
                ('int[8] x=-1;', 'int[8](x)'),
                ('array[int[8], 2] a={-1, 1}; int i=0;', 'a[i]')):
            with self.subTest(operand=operand, declaration=declaration):
                prefix = 'OPENQASM 3; ' + declaration
                direct = convert(prefix + f' bit[8] b=bit[8]({operand});')
                bridge = convert(prefix + f' bit[8] b=bit[8](uint[8]({operand}));')
                self.assertEqual(direct, bridge)

    def test_direct_bit_cast_rejects_mismatched_and_unsized_int(self):
        for declaration in ('int[4] x=-1;', 'int x=-1;'):
            with self.subTest(declaration=declaration), self.assertRaises(qasm2qcx.UnsupportedOpenQASMError):
                convert('OPENQASM 3; ' + declaration + ' bit[8] b=bit[8](x);')

    def test_direct_signed_cast_matches_explicit_bridge(self):
        for declaration, operand in (
                ('bit[8] b="10000000";', 'b'),
                ('const bit[8] b="11111111";', 'b'),
                ('bit[8] b="10000000";', 'b[0:7]'),
                ('bit[8] b="10000000"; int first=0; int last=7;', 'b[first:last]')):
            with self.subTest(operand=operand, declaration=declaration):
                prefix = 'OPENQASM 3; ' + declaration
                direct = convert(prefix + f' int[8] x=int[8]({operand});')
                bridge = convert(prefix + f' int[8] x=int[8](uint[8]({operand}));')
                self.assertEqual(direct, bridge)

    def test_direct_signed_cast_rejects_width_mismatch(self):
        with self.assertRaises(qasm2qcx.InvalidBitOperandException):
            convert('OPENQASM 3; bit[4] b="1111"; int[8] x=int[8](b);')

    def test_explicit_bridge_converts_in_both_directions(self):
        for width, pattern, value in ((1, '1', -1), (8, '10000000', -128),
                                      (8, '11111111', -1), (8, '01111111', 127)):
            with self.subTest(width=width, pattern=pattern):
                source = (f'OPENQASM 3; bit[{width}] b="{pattern}"; '
                          f'int[{width}] x=int[{width}](uint[{width}](b)); '
                          f'int[{width}] y={value}; bit[{width}] c=bit[{width}](uint[{width}](y));')
                self.assertTrue(convert(source))

    def test_bridge_rejects_mismatched_register_width(self):
        source = 'OPENQASM 3; bit[4] b="1111"; int[8] x=int[8](uint[8](b));'
        with self.assertRaises(qasm2qcx.InvalidBitOperandException):
            convert(source)


if __name__ == '__main__':
    unittest.main()
