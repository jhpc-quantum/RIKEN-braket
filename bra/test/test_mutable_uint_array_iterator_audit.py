"""Characterize UINT iterator assignments before implementing #828."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class MutableUintArrayIteratorAuditTests(unittest.TestCase):
    def test_existing_scalar_uint_assignment_operators_convert(self):
        for operator in ('=', '+=', '-=', '*=', '/=', '%=', '**=', '&=', '|=', '^=', '<<=', '>>='):
            with self.subTest(operator=operator):
                convert('OPENQASM 3; uint[4] value=uint[4](2); '
                        f'value {operator} uint[4](1);')

    def test_array_iterator_reads_and_width_widening_convert(self):
        prefix = 'OPENQASM 3; array[uint[4],3] values={1,2,3}; int first=0; uint[8] total=0; '
        for source in ('values', 'values[0:1]', 'values[first:1]'):
            with self.subTest(source=source):
                convert(prefix + f'for uint[8] value in {source} {{total+=value;}}')

    def test_assignments_to_uint_iterators_currently_rejected(self):
        prefix = 'OPENQASM 3; array[uint[4],3] values={1,2,3}; int first=0; '
        for source in ('values', 'values[0:1]', 'values[first:1]'):
            for body in ('value=uint[4](1);', 'value+=uint[4](1);',
                         'if (false) {value=uint[4](1);}'):
                with self.subTest(source=source, body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + f'for uint[4] value in {source} {{{body}}}')

    def test_uint_range_and_set_iterators_remain_unsupported(self):
        for source in ('[0:1]', '{0,1}'):
            with self.subTest(source=source), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(f'OPENQASM 3; for uint[4] value in {source} {{}}')


if __name__ == '__main__':
    unittest.main()
