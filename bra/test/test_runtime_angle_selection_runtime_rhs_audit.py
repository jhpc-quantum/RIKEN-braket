"""Check runtime RHS on runtime angle selections (#864)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class RuntimeAngleSelectionRuntimeRhsAuditTests(unittest.TestCase):
    def test_existing_fixed_rhs_and_static_destinations_convert(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; '
                  'int i=0; int j=1; int first=1; int last=2; ')
        for body in ('dst[i]="1";', 'dst[{i,j}]="10";', 'dst[2:3]=~src[first:last];'):
            with self.subTest(body=body):
                convert(prefix + body)

    def test_runtime_destinations_accept_runtime_rhs(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; '
                  'array[angle[8],2] phases={0.0,0.5}; bit[8] bits="10110000"; '
                  'int i=0; int j=1; int first=1; int last=2; int element=0; ')
        for target in ('dst[i]', 'dst[{i,j}]', 'phases[element][i]', 'phases[element][{i,j}]'):
            for rhs in ('bits[first:last]', 'src[first:last]', '~src[first:last]',
                        'rotl(bits[first:last] ^ src[first:last],1)'):
                for wrapper in ('{}', 'if(false) {{{}}}', 'for int k in [1:0] {{{}}}'):
                    with self.subTest(target=target, rhs=rhs, wrapper=wrapper):
                        convert(prefix + wrapper.format(f'{target}={rhs};'))

    def test_iterator_runtime_destination_accepts_runtime_rhs(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'int i=0; int j=1; int first=1; int last=2; ')
        for body in ('value[i]=value[first:last];', 'if(false) {value[{i,j}]=~value[first:last];}'):
            with self.subTest(body=body):
                convert(prefix + f'for angle[8] value in phases {{{body}}}')

    def test_invalid_and_compound_assignments_rejected_even_when_skipped(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; angle unsized=0.0; '
                  'const angle[8] C=0.0; bit scalar; int i=0; int j=1; int first=1; int last=2; ')
        for body in ('dst[{i,j}] ^= src[first:last];', 'dst[{i,j}]=src[first:last] & scalar;',
                     'dst[true]=src[first:last];', 'C[i]=src[first:last];',
                     'unsized[i]=src[first:last];', 'dst[i]=missing[first:last];'):
            for wrapper in ('{}', 'if(false) {{{}}}', 'for int k in [1:0] {{{}}}'):
                with self.subTest(body=body, wrapper=wrapper), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + wrapper.format(body))

    def test_shadowed_iterators_and_constant_source_convert(self):
        convert('OPENQASM 3; const angle[8] value=0.0; const bit[8] bits="10110000"; '
                'array[angle[8],1] a={0.0}; int i=0; int j=1; int first=0; int last=1; '
                'for angle[8] value in a {value[{i,j}]=bits[first:last]; '
                'for angle[8] value in a {value[{i,j}]=~value[first:last];}}')


if __name__ == '__main__':
    unittest.main()
