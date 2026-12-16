"""Characterize complex iterator assignment before implementing #832."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class MutableComplexArrayIteratorAuditTests(unittest.TestCase):
    def test_existing_scalar_complex_assignments_convert(self):
        for operator in ('=', '+=', '-=', '*=', '/='):
            with self.subTest(operator=operator):
                convert(f'OPENQASM 3; complex value=1.0im; value {operator} (1.0+2.0im);')
        for source in ('1', 'uint[4](1)', '1.5', 'true', 'bit(true)', '1.0im',
                       '1.0+2.0im', 'complex(2)', 'flag'):
            with self.subTest(source=source):
                convert(f'OPENQASM 3; bit flag; complex value=0; value={source};')

    def test_scalar_complex_unsupported_assignments(self):
        for body in ('value**=2.0;', 'value%=2.0;', 'value=missing;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; complex value=1.0im; ' + body)

    def test_array_iterator_reads_and_component_widths_convert(self):
        prefix = ('OPENQASM 3; array[complex[float[32]],3] values={1.0im,2.0im,3.0im}; '
                  'int first=0; complex total=0; ')
        for source in ('values', 'values[0:1]', 'values[first:1]'):
            for iterator in ('complex', 'complex[float[32]]', 'complex[float[64]]'):
                with self.subTest(source=source, iterator=iterator):
                    convert(prefix + f'for {iterator} value in {source} {{total+=value;}}')

    def test_iterator_power_and_remainder_writes_remain_rejected(self):
        prefix = 'OPENQASM 3; array[complex,3] values={1.0im,2.0im,3.0im}; int first=0; '
        for source in ('values', 'values[0:1]', 'values[first:1]'):
            for body in ('value**=1.0im;', 'if(false) {value%=1.0im;}'):
                with self.subTest(source=source, body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + f'for complex value in {source} {{{body}}}')

    def test_complex_range_and_set_iterators_remain_unsupported(self):
        for source in ('[0:1]', '{1.0im,2.0im}'):
            with self.subTest(source=source), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(f'OPENQASM 3; for complex value in {source} {{}}')


if __name__ == '__main__':
    unittest.main()
