"""Check angle iterator shift assignments and scalar typing."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class AngleIteratorShiftAuditTests(unittest.TestCase):
    def test_scalar_shifts_and_self_referential_counts_convert(self):
        prefix = ('OPENQASM 3; angle[4] value=angle[4]("1001"); '
                  'int count=1; uint[8] wide=2; ')
        for op in ('<<=', '>>='):
            for count in ('0', 'count', 'wide', 'uint[4](bit[4](value))'):
                with self.subTest(op=op, count=count):
                    convert(prefix + f'value {op} {count};')

    def test_scalar_invalid_count_types_rejected(self):
        prefix = ('OPENQASM 3; angle[4] value=0.0; float f=1.0; '
                  'bool b=true; bit c; angle[4] other=0.0; ')
        for op in ('<<=', '>>='):
            for count in ('f', 'b', 'c', 'other'):
                with self.subTest(op=op, count=count), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + f'value {op} {count};')

    def test_iterator_shifts_convert(self):
        prefix = 'OPENQASM 3; array[angle[4],2] a={0.0,0.5}; int first=0; int count=1; '
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for op in ('<<=', '>>='):
                for body in (f'value {op} count;', f'value {op} uint[4](bit[4](value));',
                             f'if(false) {{value {op} count;}}'):
                    with self.subTest(source=source, op=op, body=body):
                        convert(prefix + f'for angle[4] value in {source} {{{body}}}')

    def test_iterator_shifts_convert_in_empty_outer_loop(self):
        for op in ('<<=', '>>='):
            with self.subTest(op=op):
                convert('OPENQASM 3; array[angle[4],1] a={0.0}; '
                        f'for int i in [1:0] {{for angle[4] value in a {{value {op} 1;}}}}')

    def test_invalid_iterator_counts_rejected_in_skipped_paths(self):
        prefix = ('OPENQASM 3; array[angle[4],1] a={0.0}; float f=1.0; '
                  'bool b=true; bit c; angle[4] other=0.0; ')
        for op in ('<<=', '>>='):
            for count in ('f', 'b', 'c', 'other'):
                for body in (f'value {op} {count};', f'if(false) {{value {op} {count};}}'):
                    with self.subTest(op=op, count=count, body=body):
                        with self.assertRaises(qasm2qcx.QASM2QCXError):
                            convert(prefix + f'for angle[4] value in a {{{body}}}')

    def test_negative_runtime_counts_emit_assertion(self):
        for op in ('<<=', '>>='):
            with self.subTest(op=op):
                lines = convert('OPENQASM 3; array[angle[4],1] a={0.0}; int count=-1; '
                                f'for angle[4] value in a {{value {op} count;}}')
                self.assertTrue(any(line.startswith('ASSERT ') and ' >= 0' in line for line in lines))


if __name__ == '__main__':
    unittest.main()
