"""Baseline checks for the existing explicit UINT conversion bridge."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class SignedBitCastBridgeTests(unittest.TestCase):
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
