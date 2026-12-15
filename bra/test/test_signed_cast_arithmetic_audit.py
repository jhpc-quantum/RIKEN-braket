"""Baseline for conversions followed by signed arithmetic (#814)."""

import unittest

from test_qasm2qcx import convert


class SignedCastArithmeticBaselineTests(unittest.TestCase):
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
