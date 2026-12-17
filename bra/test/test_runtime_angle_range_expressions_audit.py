"""Check runtime expression assignments to angle ranges (#856)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class RuntimeAngleRangeExpressionsAuditTests(unittest.TestCase):
    def test_existing_bit_destination_and_direct_angle_copies_convert(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; bit[8] bits="10110000"; '
                  'int first=1; int last=3; ')
        for body in ('bits[first:last]=~src[first:last];',
                     'dst[first:last]=src[first:last];', 'dst[first:last]=bits[first:last];'):
            with self.subTest(body=body):
                convert(prefix + body)

    def test_nested_runtime_expressions_convert(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; '
                  'array[angle[8],2] phases={0.0,0.5}; bit[8] bits="10110000"; '
                  'int first=1; int last=3; int element=0; ')
        expressions = ('~src[first:last]', 'src[first:last] & bits[first:last]',
                       'bits[first:last] | "101"', 'src[first:last] ^ "101"',
                       'bits[first:last] << 1', 'bits[first:last] >> 1',
                       'rotl(src[first:last],1)', 'rotr(bits[first:last],1)')
        for target in ('dst[first:last]', 'phases[element][first:last]'):
            for expression in expressions:
                for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                    with self.subTest(target=target, expression=expression, wrapper=wrapper):
                        convert(prefix + wrapper.format(f'{target}={expression};'))

    def test_iterator_nested_expression_converts(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'int first=1; int last=3; ')
        for body in ('value[first:last]=~value[first:last];',
                     'if(false) {value[first:last]=~value[first:last];}'):
            with self.subTest(body=body):
                convert(prefix + f'for angle[8] value in phases {{{body}}}')

    def test_invalid_and_compound_expressions_remain_rejected(self):
        prefix = ('OPENQASM 3; angle[8] dst=0.0; angle[8] src=0.5; '
                  'bit[8] bits="10110000"; bit scalar; int first=1; int last=3; ')
        for body in ('dst[first:last] ^= ~src[first:last];',
                     'dst[first:last] = src[first:last] & scalar;',
                     'dst[first:last] = bits[true:last] ^ "101";',
                     'dst[first:last] = rotl(src[first:last],0.5);'):
            for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                with self.subTest(body=body, wrapper=wrapper), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + wrapper.format(body))


if __name__ == '__main__':
    unittest.main()
