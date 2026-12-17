"""Check direct runtime range copies into angle destinations (#854)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class RuntimeAngleRangeCopiesAuditTests(unittest.TestCase):
    def test_runtime_range_sources_already_copy_to_bit_destinations(self):
        prefix = ('OPENQASM 3; bit[8] dest="00000000"; bit[8] bits="10110000"; '
                  'angle[8] source=0.0; int first=1; int last=3; ')
        for rhs in ('bits[first:last]', 'source[first:last]'):
            with self.subTest(rhs=rhs):
                convert(prefix + f'dest[first:last]={rhs};')

    def test_runtime_range_to_angle_destinations_convert(self):
        prefix = ('OPENQASM 3; angle[8] dest=0.0; angle[8] source=0.5; '
                  'array[angle[8],2] phases={0.0,0.5}; bit[8] bits="10110000"; '
                  'int first=1; int last=3; int element=0; ')
        for target in ('dest[first:last]', 'phases[element][first:last]'):
            for rhs in ('bits[first:last]', 'source[first:last]', 'phases[element][first:last]'):
                for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                    with self.subTest(target=target, rhs=rhs, wrapper=wrapper):
                        convert(prefix + wrapper.format(f'{target}={rhs};'))

    def test_runtime_range_to_iterator_converts(self):
        prefix = ('OPENQASM 3; array[angle[8],2] phases={0.0,0.5}; '
                  'bit[8] bits="10110000"; int first=1; int last=3; ')
        for rhs in ('bits[first:last]', 'value[first:last]'):
            for body in (f'value[first:last]={rhs};', f'if(false) {{value[first:last]={rhs};}}'):
                with self.subTest(rhs=rhs, body=body):
                    convert(prefix + f'for angle[8] value in phases {{{body}}}')

    def test_nested_and_compound_runtime_sources_remain_unsupported(self):
        prefix = ('OPENQASM 3; angle[8] dest=0.0; angle[8] source=0.5; '
                  'bit[8] bits="10110000"; int first=1; int last=3; ')
        for body in ('dest[first:last]=~source[first:last];',
                     'dest[first:last]=bits[first:last] ^ bits[first:last];',
                     'dest[first:last]^=source[first:last];'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + body)

    def test_invalid_sources_and_destinations_are_rejected_when_skipped(self):
        prefix = ('OPENQASM 3; angle[8] dest=0.0; angle unsized=0.0; const angle[8] C=0.0; '
                  'bit[8] bits="10110000"; int first=1; int last=3; ')
        for body in ('dest[first:last]=missing[first:last];',
                     'dest[first:last]=unsized[first:last];',
                     'C[first:last]=bits[first:last];',
                     'dest[first:last]=bits[true:last];'):
            for wrapper in ('{}', 'if(false) {{{}}}', 'for int i in [1:0] {{{}}}'):
                with self.subTest(body=body, wrapper=wrapper), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + wrapper.format(body))

    def test_constant_source_and_nested_iterator_shadowing_convert(self):
        convert('OPENQASM 3; const bit[8] bits="10110000"; const angle[8] value=0.0; '
                'array[angle[8],1] a={0.0}; int first=0; int last=3; '
                'for angle[8] value in a {value[first:last]=bits[first:last]; '
                'for angle[8] value in a {value[first:last]=value[first:last];}}')


if __name__ == '__main__':
    unittest.main()
