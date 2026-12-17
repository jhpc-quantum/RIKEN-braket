"""Check plain runtime angle range assignments (#848)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class RuntimeAngleRangeAssignmentAuditTests(unittest.TestCase):
    def test_existing_static_destinations_and_runtime_range_reads_convert(self):
        prefix = ('OPENQASM 3; angle[8] phase=0.0; int first=1; int last=3; '
                  'bit[3] rhs="101"; bit[3] result; ')
        for body in ('phase[1:3]=rhs;', 'phase[1:3]=~rhs;', 'result=phase[first:last];'):
            with self.subTest(body=body):
                convert(prefix + body)

    def test_scalar_and_array_runtime_range_destinations_convert(self):
        prefix = ('OPENQASM 3; angle[8] phase=0.0; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; int element=0; bit[3] rhs="101"; ')
        for target in ('phase[first:last]', 'phases[element][first:last]'):
            for rhs in ('rhs', '"101"', '~rhs'):
                for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                    body = f'{target} = {rhs};'
                    with self.subTest(target=target, rhs=rhs, wrapper=wrapper):
                        convert(prefix + wrapper.format(body))

    def test_iterator_runtime_range_destinations_convert(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; bit[3] rhs="101"; ')
        for source in ('phases', 'phases[0:1]', 'phases[first:last]'):
            for body in ('value[first:last]=rhs;', 'if(false) {value[first:last]=rhs;}'):
                loop = f'for angle[8] value in {source} {{{body}}}'
                for wrapper in ('{}', 'for int i in [1:0] {{{}}}'):
                    with self.subTest(source=source, body=body, wrapper=wrapper):
                        convert(prefix + wrapper.format(loop))

    def test_overlapping_rhs_and_iterator_shadowing_convert(self):
        convert('OPENQASM 3; const angle[8] value=0.0; '
                'array[angle[8],1] a={0.0}; int first=0; int last=3; '
                'for angle[8] value in a {value[first:last]=value[3:-1:0]; '
                'for angle[8] value in a {value[first:last]=value[0:3];}}')

    def test_invalid_and_out_of_scope_destinations_rejected(self):
        prefix = ('OPENQASM 3; angle[8] phase=0.0; angle unsized=0.0; '
                  'const angle[8] C=0.0; int first=1; int last=3; '
                  'bit scalar; bit[3] rhs="101"; ')
        for body in ('phase[first:last] = scalar;', 'phase[first:last] = 1;',
                     'phase[first:last] ^= rhs;', 'phase[first:last] <<= 1;',
                     'C[first:last] = rhs;', 'unsized[first:last] = rhs;',
                     'phase[first:last] = phase[first:last];'):
            for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                with self.subTest(body=body, wrapper=wrapper), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + wrapper.format(body))

    def test_bit_register_runtime_range_destination_already_converts(self):
        convert('OPENQASM 3; bit[8] target="00000000"; bit[3] rhs="101"; '
                'int first=1; int last=3; target[first:last]=rhs;')


if __name__ == '__main__':
    unittest.main()
