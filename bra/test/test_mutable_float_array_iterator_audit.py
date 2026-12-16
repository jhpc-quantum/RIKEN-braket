"""Characterize float iterator assignment before implementing #830."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class MutableFloatArrayIteratorAuditTests(unittest.TestCase):
    def test_existing_scalar_float_assignments_convert(self):
        for operator in ('=', '+=', '-=', '*=', '/='):
            with self.subTest(operator=operator):
                convert(f'OPENQASM 3; float value=2.0; value {operator} 1.0;')
        for source in ('1', 'uint[4](1)', '1.5', 'true', 'bit(true)', 'float(1.0im)'):
            with self.subTest(source=source):
                convert(f'OPENQASM 3; float value=0.0; value={source};')

    def test_scalar_float_unsupported_assignments(self):
        for body in ('value**=2.0;', 'value%=2.0;', 'value=1.0im;', 'value=missing;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; float value=2.0; ' + body)

    def test_array_iterator_reads_and_widths_convert(self):
        prefix = 'OPENQASM 3; array[float[32],3] values={1.0,2.0,3.0}; int first=0; float total=0.0; '
        for source in ('values', 'values[0:1]', 'values[first:1]'):
            for iterator in ('float', 'float[32]', 'float[64]'):
                with self.subTest(source=source, iterator=iterator):
                    convert(prefix + f'for {iterator} value in {source} {{total+=value;}}')

    def test_iterator_power_and_remainder_writes_remain_rejected(self):
        prefix = 'OPENQASM 3; array[float,3] values={1.0,2.0,3.0}; int first=0; '
        for source in ('values', 'values[0:1]', 'values[first:1]'):
            for body in ('value**=1.0;', 'if(false) {value%=1.0;}'):
                with self.subTest(source=source, body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + f'for float value in {source} {{{body}}}')

    def test_float_range_and_set_iterators_remain_unsupported(self):
        for source in ('[0:1]', '{1.0,2.0}'):
            with self.subTest(source=source), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(f'OPENQASM 3; for float value in {source} {{}}')


if __name__ == '__main__':
    unittest.main()
