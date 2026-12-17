"""Check runtime angle-range shift assignments (#852)."""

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

    def test_scalar_and_array_runtime_shifts_convert(self):
        prefix = ('OPENQASM 3; angle[8] phase=0.0; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; int element=0; int count=1; ')
        for target in ('phase[first:last]', 'phases[element][first:last]'):
            for op in ('<<=', '>>='):
                for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                    with self.subTest(target=target, op=op, wrapper=wrapper):
                        convert(prefix + wrapper.format(f'{target} {op} count;'))

    def test_iterator_runtime_shifts_convert(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; uint count=1; ')
        for op in ('<<=', '>>='):
            for body in (f'value[first:last] {op} count;', f'if(false) {{value[first:last] {op} count;}}'):
                with self.subTest(op=op, body=body):
                    convert(prefix + f'for angle[8] value in phases {{{body}}}')

    def test_invalid_counts_and_targets_rejected_even_when_skipped(self):
        prefix = ('OPENQASM 3; angle[8] phase=0.0; angle unsized=0.0; const angle[8] C=0.0; '
                  'int first=1; int last=3; float f=1.0; bool b=true; bit scalar; ')
        for body in ('phase[first:last] <<= f;', 'phase[first:last] >>= b;',
                     'phase[first:last] <<= scalar;', 'phase[first:last] >>= phase;',
                     'unsized[first:last] <<= 1;', 'C[first:last] >>= 1;'):
            for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                with self.subTest(body=body, wrapper=wrapper), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + wrapper.format(body))

    def test_self_referential_count_and_shadowing_convert(self):
        convert('OPENQASM 3; const angle[8] value=0.0; array[angle[8],1] a={0.0}; '
                'int first=1; int last=3; for angle[8] value in a {'
                'value[first:last] <<= popcount(value[0:2]); '
                'for angle[8] value in a {value[first:last] >>= uint(1);}}')


if __name__ == '__main__':
    unittest.main()
