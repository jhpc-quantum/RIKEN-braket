"""Check runtime RHS compounds on static angle selections (#862)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class StaticAngleSelectionRuntimeCompoundsAuditTests(unittest.TestCase):
    def test_existing_plain_and_fixed_width_compounds_convert(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; '
                  'bit[3] rhs="101"; int first=1; int last=3; ')
        for body in ('dst[2:4]=~src[first:last];', 'dst[2:4]&=rhs;',
                     'dst[2:4]|=rhs;', 'dst[2:4]^=rhs;', 'dst[first:last]^=~src[first:last];'):
            with self.subTest(body=body):
                convert(prefix + body)

    def test_runtime_rhs_compounds_convert(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; '
                  'array[angle[8],2] phases={0.0,0.5}; bit[8] bits="10110000"; '
                  'int first=1; int last=3; int element=0; ')
        for target in ('dst[0]', 'dst[{0,2,4}]', 'dst[2:4]', 'phases[element][2:4]'):
            for rhs in ('bits[first:last]', 'src[first:last]', '~src[first:last]',
                        'bits[first:last] ^ src[first:last]'):
                for op in ('&=', '|=', '^='):
                    for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                        with self.subTest(target=target, rhs=rhs, op=op, wrapper=wrapper):
                            convert(prefix + wrapper.format(f'{target} {op} {rhs};'))

    def test_iterator_runtime_rhs_compounds_convert(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; ')
        for op in ('&=', '|=', '^='):
            for rhs in ('value[first:last]', '~value[first:last]'):
                with self.subTest(op=op, rhs=rhs):
                    convert(prefix + f'for angle[8] value in phases {{value[2:4] {op} {rhs};}}')

    def test_invalid_types_and_targets_rejected_even_when_skipped(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.0; angle unsized=0.0; '
                  'const angle[8] C=0.0; bit scalar; int first=1; int last=3; ')
        for body in ('dst[2:4]^=src[first:last] & scalar;', 'dst[2:4]|=unsized[first:last];',
                     'dst[2:4]&=missing[first:last];', 'C[2:4]^=src[first:last];',
                     'dst[{1,1}]^=src[first:last];', 'dst[8]^=src[first:last];'):
            for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                with self.subTest(body=body, wrapper=wrapper), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + wrapper.format(body))

    def test_nested_iterator_shadowing_and_empty_loop_convert(self):
        prefix = ('OPENQASM 3; const angle[8] value=0.0; array[angle[8],1] a={0.0}; '
                  'int first=0; int last=2; ')
        loop = ('for angle[8] value in a {value[2:4]^=~value[first:last]; '
                'for angle[8] value in a {value[0:2]|=value[first:last];}}')
        for wrapper in ('{}', 'for int i in [1:0] {{{}}}'):
            with self.subTest(wrapper=wrapper):
                convert(prefix + wrapper.format(loop))


if __name__ == '__main__':
    unittest.main()
