"""Check angle iterator bitwise assignments and scalar typing."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class AngleIteratorBitwiseAuditTests(unittest.TestCase):
    def test_scalar_bitwise_assignments_convert(self):
        prefix = ('OPENQASM 3; angle[4] value=angle[4]("0111"); '
                  'angle[8] other=angle[8]("10000001"); ')
        for op in ('&=', '|=', '^='):
            for rhs in ('other', '~value', 'value | other'):
                with self.subTest(op=op, rhs=rhs):
                    convert(prefix + f'value {op} {rhs};')

    def test_scalar_invalid_operand_types_are_rejected(self):
        prefix = ('OPENQASM 3; angle[4] value=0.0; uint[4] u=1; '
                  'int i=1; float f=1.0; bool b=true; bit c; ')
        for op in ('&=', '|=', '^='):
            for rhs in ('u', 'i', 'f', 'b', 'c'):
                with self.subTest(op=op, rhs=rhs), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + f'value {op} {rhs};')

    def test_iterator_bitwise_assignments_convert(self):
        prefix = ('OPENQASM 3; array[angle[4],2] a={0.0,0.5}; '
                  'int first=0; angle[8] other=0.5; ')
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for op in ('&=', '|=', '^='):
                for body in (f'value {op} other;', f'value {op} ~value;',
                             f'if(false) {{value {op} other;}}'):
                    with self.subTest(source=source, op=op, body=body):
                        convert(prefix + f'for angle[4] value in {source} {{{body}}}')

    def test_bitwise_assignments_convert_in_empty_outer_loop(self):
        for op in ('&=', '|=', '^='):
            with self.subTest(op=op):
                convert('OPENQASM 3; array[angle[4],1] a={0.0}; '
                        f'for int i in [1:0] {{for angle[4] value in a {{value {op} value;}}}}')

    def test_invalid_iterator_operands_rejected_even_in_skipped_paths(self):
        prefix = ('OPENQASM 3; array[angle[4],1] a={0.0}; uint[4] u=1; '
                  'int i=1; float f=1.0; bool b=true; bit c; ')
        for op in ('&=', '|=', '^='):
            for rhs in ('u', 'i', 'f', 'b', 'c'):
                for body in (f'value {op} {rhs};', f'if(false) {{value {op} {rhs};}}'):
                    with self.subTest(op=op, rhs=rhs, body=body):
                        with self.assertRaises(qasm2qcx.QASM2QCXError):
                            convert(prefix + f'for angle[4] value in a {{{body}}}')

    def test_other_iterator_writes_remain_unsupported(self):
        prefix = 'OPENQASM 3; array[angle[4],1] a={0.0}; '
        for body in ('value <<= 1;', 'value >>= 1;', 'value[0] = 1;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + f'for angle[4] value in a {{{body}}}')


if __name__ == '__main__':
    unittest.main()
