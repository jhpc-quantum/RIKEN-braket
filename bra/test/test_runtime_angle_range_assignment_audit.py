"""Characterize runtime angle range destinations before #848."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class RuntimeAngleRangeAssignmentAuditTests(unittest.TestCase):
    def test_existing_static_destinations_and_runtime_range_reads_convert(self):
        prefix = ('OPENQASM 3; angle[8] phase=0.0; int first=1; int last=3; '
                  'bit[3] rhs="101"; bit[3] result; ')
        for body in ('phase[1:3]=rhs;', 'phase[1:3]=~rhs;', 'result=phase[first:last];'):
            with self.subTest(body=body):
                convert(prefix + body)

    def test_scalar_and_array_runtime_range_destinations_rejected(self):
        prefix = ('OPENQASM 3; angle[8] phase=0.0; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; int element=0; bit[3] rhs="101"; ')
        for target in ('phase[first:last]', 'phases[element][first:last]'):
            for rhs in ('rhs', '"101"', '~rhs'):
                for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                    body = f'{target} = {rhs};'
                    with self.subTest(target=target, rhs=rhs, wrapper=wrapper):
                        with self.assertRaises(qasm2qcx.QASM2QCXError):
                            convert(prefix + wrapper.format(body))

    def test_iterator_runtime_range_destinations_rejected(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; bit[3] rhs="101"; ')
        for body in ('value[first:last]=rhs;', 'if(false) {value[first:last]=rhs;}'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + f'for angle[8] value in phases {{{body}}}')

    def test_bit_register_runtime_range_destination_already_converts(self):
        convert('OPENQASM 3; bit[8] target="00000000"; bit[3] rhs="101"; '
                'int first=1; int last=3; target[first:last]=rhs;')


if __name__ == '__main__':
    unittest.main()
