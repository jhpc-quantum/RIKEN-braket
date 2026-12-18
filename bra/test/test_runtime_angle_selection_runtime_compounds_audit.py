"""Check runtime RHS compounds on runtime angle selections (#866)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class RuntimeAngleSelectionRuntimeCompoundsAuditTests(unittest.TestCase):
    def test_existing_plain_and_fixed_width_compounds_convert(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; '
                  'bit[2] rhs="10"; int i=0; int j=1; int first=1; int last=2; ')
        for body in ('dst[{i,j}]=~src[first:last];', 'dst[{i,j}]&=rhs;',
                     'dst[{i,j}]|=rhs;', 'dst[{i,j}]^=rhs;', 'dst[2:3]^=~src[first:last];'):
            with self.subTest(body=body):
                convert(prefix + body)

    def test_runtime_rhs_compounds_convert(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; '
                  'array[angle[8],2] phases={0.0,0.5}; bit[8] bits="10110000"; '
                  'int i=0; int j=1; int first=1; int last=2; int element=0; ')
        for target in ('dst[i]', 'dst[{i,j}]', 'phases[element][i]', 'phases[element][{i,j}]'):
            for rhs in ('bits[first:last]', 'src[first:last]', '~src[first:last]',
                        'bits[first:last] ^ src[first:last]'):
                for op in ('&=', '|=', '^='):
                    for wrapper in ('{}', 'if(false) {{{}}}', 'for int k in [1:0] {{{}}}'):
                        with self.subTest(target=target, rhs=rhs, op=op, wrapper=wrapper):
                            convert(prefix + wrapper.format(f'{target} {op} {rhs};'))

    def test_iterator_runtime_rhs_compounds_convert(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'int i=0; int j=1; int first=1; int last=2; ')
        for op in ('&=', '|=', '^='):
            for rhs in ('value[first:last]', '~value[first:last]'):
                with self.subTest(op=op, rhs=rhs):
                    convert(prefix + f'for angle[8] value in phases {{value[{{i,j}}] {op} {rhs};}}')

    def test_invalid_types_and_targets_rejected_even_when_skipped(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.0; angle unsized=0.0; '
                  'const angle[8] C=0.0; bit scalar; int i=0; int j=1; int first=1; int last=2; ')
        for body in ('dst[{i,j}]^=src[first:last] & scalar;', 'dst[i]|=unsized[first:last];',
                     'dst[i]&=missing[first:last];', 'C[i]^=src[first:last];',
                     'dst[true]^=src[first:last];'):
            for wrapper in ('{}', 'if(false) {{{}}}', 'for int k in [1:0] {{{}}}'):
                with self.subTest(body=body, wrapper=wrapper), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + wrapper.format(body))

    def test_nested_iterator_shadowing_and_empty_loop_convert(self):
        prefix = ('OPENQASM 3; const angle[8] value=0.0; array[angle[8],1] a={0.0}; '
                  'int i=0; int j=1; int first=0; int last=1; ')
        loop = ('for angle[8] value in a {value[{i,j}]^=~value[first:last]; '
                'for angle[8] value in a {value[{i,j}]|=value[first:last];}}')
        for wrapper in ('{}', 'for int k in [1:0] {{{}}}'):
            with self.subTest(wrapper=wrapper):
                convert(prefix + wrapper.format(loop))


if __name__ == '__main__':
    unittest.main()
