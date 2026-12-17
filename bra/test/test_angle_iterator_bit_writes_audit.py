"""Check scalar and iterator angle selection writes (#846)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class AngleIteratorBitWritesAuditTests(unittest.TestCase):
    def test_scalar_supported_selection_forms_and_operators(self):
        prefix = 'OPENQASM 3; angle[4] a=0.0; int i=0; int j=1; '
        for target, rhs in (('a[0]', '"1"'), ('a[i]', '"1"'),
                            ('a[{0,2}]', '"10"'), ('a[{i,j}]', '"10"'),
                            ('a[0:1]', '"10"')):
            for op in ('=', '&=', '|=', '^=', '<<=', '>>='):
                with self.subTest(target=target, op=op):
                    convert(prefix + f'{target} {op} ' + ('1' if op in ('<<=', '>>=') else rhs) + ';')

    def test_scalar_runtime_range_destination_remains_unsupported(self):
        prefix = 'OPENQASM 3; angle[4] a=0.0; int i=0; int j=1; '
        for body in ('a[i:j]="10";', 'a[i:j]^="10";', 'a[i:j]<<=1;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + body)

    def test_iterator_selection_writes_convert(self):
        prefix = ('OPENQASM 3; array[angle[4],2] a={0.0,0.5}; '
                  'int first=0; int i=0; int j=1; ')
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for target, rhs in (('value[0]', '"1"'), ('value[i]', '"1"'),
                                ('value[{0,2}]', '"10"'), ('value[{i,j}]', '"10"'),
                                ('value[0:1]', '"10"')):
                for op in ('=', '&=', '|=', '^=', '<<=', '>>='):
                    body = f'{target} {op} ' + ('1' if op in ('<<=', '>>=') else rhs) + ';'
                    with self.subTest(source=source, body=body):
                        convert(prefix + f'for angle[4] value in {source} {{{body}}}')

    def test_skipped_and_empty_loop_writes_convert(self):
        prefix = 'OPENQASM 3; array[angle[4],1] a={0.0}; '
        for body in ('if(false) {value[0]="1";}', 'value[0]="1";'):
            loop = f'for angle[4] value in a {{{body}}}'
            with self.subTest(body=body):
                convert(prefix + ('for int i in [1:0] {' + loop + '}' if body.startswith('value') else loop))

    def test_invalid_writes_rejected_even_when_skipped(self):
        prefix = 'OPENQASM 3; array[angle[4],1] a={0.0}; '
        for body in ('value[4]="1";', 'value[0]="11";', 'value[0]=1;',
                     'value[0]+="1";', 'value[{0,0}]="11";'):
            for wrapper in ('{}', 'if(false) {{{}}}'):
                with self.subTest(body=body, wrapper=wrapper), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + 'for angle[4] value in a {' + wrapper.format(body) + '}')

    def test_shadowing_and_non_angle_targets(self):
        convert('OPENQASM 3; const angle[4] value=0.0; array[angle[4],1] a={0.0}; '
                'for angle[4] value in a {value[0]="1"; '
                'for angle[4] value in a {value[1]="1";} value[2]="1";}')
        for body in ('for angle value in a {value[0]="1";}',
                     'for int value in [0:1] {value[0]="1";}'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; array[angle[4],1] a={0.0}; ' + body)


if __name__ == '__main__':
    unittest.main()
