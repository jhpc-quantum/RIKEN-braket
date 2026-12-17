"""Characterize runtime RHS expressions into static angle selections (#860)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class StaticAngleSelectionRuntimeRhsAuditTests(unittest.TestCase):
    def test_existing_static_and_runtime_destinations_convert(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; '
                  'bit[8] bits="10110000"; int first=1; int last=3; ')
        for body in ('dst[2:4]="101";', 'bits[2:4]=~src[first:last];',
                     'dst[first:last]=~src[first:last];'):
            with self.subTest(body=body):
                convert(prefix + body)

    def test_static_angle_destinations_currently_reject_runtime_rhs(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; '
                  'array[angle[8],2] phases={0.0,0.5}; bit[8] bits="10110000"; '
                  'int first=1; int last=3; int element=0; ')
        for target in ('dst[0]', 'dst[{0,2,4}]', 'dst[2:4]',
                       'phases[element][2:4]'):
            for rhs in ('bits[first:last]', 'src[first:last]', '~src[first:last]',
                        'rotl(bits[first:last] ^ src[first:last],1)'):
                for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                    with self.subTest(target=target, rhs=rhs, wrapper=wrapper):
                        with self.assertRaises(qasm2qcx.QASM2QCXError):
                            convert(prefix + wrapper.format(f'{target}={rhs};'))

    def test_iterator_static_destination_currently_rejects_runtime_rhs(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; ')
        for body in ('value[2:4]=value[first:last];', 'if(false) {value[2:4]=~value[first:last];}'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + f'for angle[8] value in phases {{{body}}}')


if __name__ == '__main__':
    unittest.main()
