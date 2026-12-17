"""Characterize runtime angle-range shift assignments before #852."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class RuntimeAngleRangeShiftsAuditTests(unittest.TestCase):
    def test_existing_static_angle_and_runtime_register_shifts_convert(self):
        prefix = ('OPENQASM 3; angle[8] phase=0.0; bit[8] bits="10101010"; '
                  'int first=1; int last=3; int count=1; ')
        for op in ('<<=', '>>='):
            for target in ('phase[1:3]', 'bits[first:last]'):
                with self.subTest(op=op, target=target):
                    convert(prefix + f'{target} {op} count;')

    def test_scalar_and_array_runtime_shifts_currently_rejected(self):
        prefix = ('OPENQASM 3; angle[8] phase=0.0; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; int element=0; int count=1; ')
        for target in ('phase[first:last]', 'phases[element][first:last]'):
            for op in ('<<=', '>>='):
                for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                    with self.subTest(target=target, op=op, wrapper=wrapper):
                        with self.assertRaises(qasm2qcx.QASM2QCXError):
                            convert(prefix + wrapper.format(f'{target} {op} count;'))

    def test_iterator_runtime_shifts_currently_rejected(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; uint count=1; ')
        for op in ('<<=', '>>='):
            for body in (f'value[first:last] {op} count;', f'if(false) {{value[first:last] {op} count;}}'):
                with self.subTest(op=op, body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + f'for angle[8] value in phases {{{body}}}')


if __name__ == '__main__':
    unittest.main()
