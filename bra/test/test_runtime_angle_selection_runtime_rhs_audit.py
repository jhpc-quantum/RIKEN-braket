"""Characterize runtime RHS on runtime angle selections before #864."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class RuntimeAngleSelectionRuntimeRhsAuditTests(unittest.TestCase):
    def test_existing_fixed_rhs_and_static_destinations_convert(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; '
                  'int i=0; int j=1; int first=1; int last=2; ')
        for body in ('dst[i]="1";', 'dst[{i,j}]="10";', 'dst[2:3]=~src[first:last];'):
            with self.subTest(body=body):
                convert(prefix + body)

    def test_runtime_destinations_currently_reject_runtime_rhs(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; '
                  'array[angle[8],2] phases={0.0,0.5}; bit[8] bits="10110000"; '
                  'int i=0; int j=1; int first=1; int last=2; int element=0; ')
        for target in ('dst[i]', 'dst[{i,j}]', 'phases[element][i]', 'phases[element][{i,j}]'):
            for rhs in ('bits[first:last]', 'src[first:last]', '~src[first:last]',
                        'rotl(bits[first:last] ^ src[first:last],1)'):
                for wrapper in ('{}', 'if(false) {{{}}}', 'for int k in [1:0] {{{}}}'):
                    with self.subTest(target=target, rhs=rhs, wrapper=wrapper):
                        with self.assertRaises(qasm2qcx.QASM2QCXError):
                            convert(prefix + wrapper.format(f'{target}={rhs};'))

    def test_iterator_runtime_destination_currently_rejects_runtime_rhs(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'int i=0; int j=1; int first=1; int last=2; ')
        for body in ('value[i]=value[first:last];', 'if(false) {value[{i,j}]=~value[first:last];}'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + f'for angle[8] value in phases {{{body}}}')


if __name__ == '__main__':
    unittest.main()
