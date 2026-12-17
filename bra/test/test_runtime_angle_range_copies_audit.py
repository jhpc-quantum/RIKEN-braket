"""Characterize direct runtime range copies into angle destinations (#854)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class RuntimeAngleRangeCopiesAuditTests(unittest.TestCase):
    def test_runtime_range_sources_already_copy_to_bit_destinations(self):
        prefix = ('OPENQASM 3; bit[8] dest="00000000"; bit[8] bits="10110000"; '
                  'angle[8] source=0.0; int first=1; int last=3; ')
        for rhs in ('bits[first:last]', 'source[first:last]'):
            with self.subTest(rhs=rhs):
                convert(prefix + f'dest[first:last]={rhs};')

    def test_runtime_range_to_angle_destinations_currently_rejected(self):
        prefix = ('OPENQASM 3; angle[8] dest=0.0; angle[8] source=0.5; '
                  'array[angle[8],2] phases={0.0,0.5}; bit[8] bits="10110000"; '
                  'int first=1; int last=3; int element=0; ')
        for target in ('dest[first:last]', 'phases[element][first:last]'):
            for rhs in ('bits[first:last]', 'source[first:last]', 'phases[element][first:last]'):
                for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                    with self.subTest(target=target, rhs=rhs, wrapper=wrapper):
                        with self.assertRaises(qasm2qcx.QASM2QCXError):
                            convert(prefix + wrapper.format(f'{target}={rhs};'))

    def test_runtime_range_to_iterator_currently_rejected(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'bit[8] bits="10110000"; int first=1; int last=3; ')
        for rhs in ('bits[first:last]', 'value[first:last]'):
            for body in (f'value[first:last]={rhs};', f'if(false) {{value[first:last]={rhs};}}'):
                with self.subTest(rhs=rhs, body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + f'for angle[8] value in phases {{{body}}}')


if __name__ == '__main__':
    unittest.main()
