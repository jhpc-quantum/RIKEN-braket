"""Check runtime angle-range bitwise compounds (#850)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class RuntimeAngleRangeBitwiseAuditTests(unittest.TestCase):
    def test_fixed_angle_selection_compounds_convert(self):
        prefix = ('OPENQASM 3; angle[8] phase=0.0; int index=1; '
                  'bit[3] rhs="101"; ')
        for target, operand in (('phase[1:3]', 'rhs'),
                                ('phase[{index,2,3}]', 'rhs'),
                                ('phase[0:2]', 'phase[2:4]')):
            for op in ('&=', '|=', '^='):
                with self.subTest(target=target, op=op):
                    convert(prefix + f'{target} {op} {operand};')

    def test_runtime_register_range_compounds_convert(self):
        prefix = ('OPENQASM 3; bit[8] target="00000000"; bit[3] rhs="101"; '
                  'int first=1; int last=3; ')
        for op in ('&=', '|=', '^='):
            with self.subTest(op=op):
                convert(prefix + f'target[first:last] {op} rhs;')

    def test_runtime_angle_range_compounds_convert(self):
        prefix = ('OPENQASM 3; angle[8] phase=0.0; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; int element=0; bit[3] rhs="101"; ')
        for target in ('phase[first:last]', 'phases[element][first:last]'):
            for op in ('&=', '|=', '^='):
                for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                    with self.subTest(target=target, op=op, wrapper=wrapper):
                        convert(prefix + wrapper.format(f'{target} {op} rhs;'))

    def test_iterator_runtime_range_compounds_convert(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; bit[3] rhs="101"; ')
        for op in ('&=', '|=', '^='):
            for body in (f'value[first:last] {op} rhs;', f'if(false) {{value[first:last] {op} rhs;}}'):
                with self.subTest(op=op, body=body):
                    convert(prefix + f'for angle[8] value in phases {{{body}}}')

    def test_invalid_operands_and_unsupported_operations_rejected(self):
        prefix = ('OPENQASM 3; angle[8] phase=0.0; int first=1; int last=3; '
                  'bit scalar; bit[3] rhs="101"; ')
        for body in ('phase[first:last] &= scalar;', 'phase[first:last] |= 1;',
                     'phase[first:last] <<= 1;', 'phase[first:last] ^= phase[first:last];'):
            for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                with self.subTest(body=body, wrapper=wrapper), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + wrapper.format(body))

    def test_fixed_rhs_self_reference_and_shadowing_convert(self):
        convert('OPENQASM 3; const angle[8] value=0.0; array[angle[8],1] a={0.0}; '
                'int first=1; int last=3; for angle[8] value in a {'
                'value[first:last] ^= value[0:2]; '
                'for angle[8] value in a {value[first:last] |= value[2:4];}}')


if __name__ == '__main__':
    unittest.main()
