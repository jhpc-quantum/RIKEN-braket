"""Characterize angle iterator assignment before implementing #836."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class MutableAngleArrayIteratorAuditTests(unittest.TestCase):
    def test_existing_scalar_angle_assignment_sources(self):
        prefix = ('OPENQASM 3; angle[4] value=0.0; angle[8] wide=angle[8]("10101010"); '
                  'float f=0.5; uint[4] u=1; bit[4] bits="1010"; ')
        for source in ('0.0', 'pi', 'f', 'angle[4]("0011")', 'wide',
                       'value', 'angle[4](bits)'):
            with self.subTest(source=source):
                convert(prefix + f'value={source};')
        for source in ('bits', 'u', '0', 'true', '1.0im', 'missing'):
            with self.subTest(source=source), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + f'value={source};')

    def test_scalar_assignment_resizes_angles(self):
        lines = convert('OPENQASM 3; angle[4] narrow=angle[4]("0011"); '
                        'angle[8] wide=0.0; wide=narrow; narrow=wide;')
        self.assertTrue(any(' <<= 4' in line for line in lines))
        self.assertTrue(any(' >>= 4' in line for line in lines))

    def test_array_iterator_reads_and_widening_convert(self):
        prefix = ('OPENQASM 3; array[angle[4],3] phases={0.0,0.5,1.0}; '
                  'int first=0; angle[8] total=0.0; ')
        for source in ('phases', 'phases[0:1]', 'phases[first:1]'):
            for iterator in ('angle[4]', 'angle[8]', 'angle'):
                with self.subTest(source=source, iterator=iterator):
                    convert(prefix + f'for {iterator} value in {source} {{total=value;}}')

    def test_iterator_compound_and_bit_writes_remain_rejected(self):
        prefix = 'OPENQASM 3; array[angle[4],3] phases={0.0,0.5,1.0}; int first=0; '
        for source in ('phases', 'phases[0:1]', 'phases[first:1]'):
            for body in ('value&=angle[4]("0011");',
                         'if(false) {value&=angle[4]("0011");}', 'value[0]="1";'):
                with self.subTest(source=source, body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + f'for angle[4] value in {source} {{{body}}}')

    def test_angle_range_and_set_iterators_remain_unsupported(self):
        for source in ('[0:1]', '{0.0,0.5}'):
            with self.subTest(source=source), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(f'OPENQASM 3; for angle[4] value in {source} {{}}')


if __name__ == '__main__':
    unittest.main()
