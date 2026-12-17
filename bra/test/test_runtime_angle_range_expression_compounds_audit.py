"""Characterize runtime RHS compounds into angle ranges before #858."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class RuntimeAngleRangeExpressionCompoundsAuditTests(unittest.TestCase):
    def test_existing_plain_and_fixed_width_compounds_convert(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; bit[8] bits="10110000"; '
                  'bit[3] rhs="101"; int first=1; int last=3; ')
        for body in ('dst[first:last]=src[first:last];', 'dst[first:last]=~bits[first:last];',
                     'dst[first:last]&=rhs;', 'dst[first:last]|=rhs;', 'dst[first:last]^=rhs;',
                     'bits[first:last]^=~src[first:last];'):
            with self.subTest(body=body):
                convert(prefix + body)

    def test_runtime_rhs_compounds_currently_rejected(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; '
                  'array[angle[8],2] phases={0.0,0.5}; bit[8] bits="10110000"; '
                  'int first=1; int last=3; int element=0; ')
        for target in ('dst[first:last]', 'phases[element][first:last]'):
            for rhs in ('bits[first:last]', 'src[first:last]', '~src[first:last]',
                        'bits[first:last] ^ src[first:last]'):
                for op in ('&=', '|=', '^='):
                    for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                        with self.subTest(target=target, rhs=rhs, op=op, wrapper=wrapper):
                            with self.assertRaises(qasm2qcx.QASM2QCXError):
                                convert(prefix + wrapper.format(f'{target} {op} {rhs};'))

    def test_iterator_runtime_rhs_compounds_currently_rejected(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; ')
        for op in ('&=', '|=', '^='):
            for rhs in ('value[first:last]', '~value[first:last]'):
                with self.subTest(op=op, rhs=rhs), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + f'for angle[8] value in phases {{value[first:last] {op} {rhs};}}')


if __name__ == '__main__':
    unittest.main()
