"""Additive compound assignment to angle array iterators (#838)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class AngleIteratorAdditiveTests(unittest.TestCase):
    def test_supported_assignments_and_cleanup(self):
        prefix = ('array[angle[4],2] a={0.0,0.5}; int first=0; '
                  'angle[8] fine=angle[8]("00000001"); ')
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for iterator in ('angle[4]', 'angle[8]', 'angle'):
                for body in ('value+=value;', 'value-=value;', 'value+=fine;', 'value-=fine;'):
                    with self.subTest(source=source, iterator=iterator, body=body):
                        program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + prefix +
                            f'for {iterator} value in {source} {{{body}}}')
                        converter = qasm2qcx.QASM2QCXConverter(program)
                        converter.visit(program)
                        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_mixed_width_subtraction_precedes_narrowing(self):
        lines = convert('OPENQASM 3; array[angle[4],1] a={0.0}; '
                        'angle[8] fine=angle[8]("00000001"); '
                        'for angle[4] value in a {value-=fine;}')
        subtraction = next(i for i, line in enumerate(lines) if ' -= ' in line)
        narrowing = next(i for i, line in enumerate(lines) if ' >>= 4' in line)
        self.assertLess(subtraction, narrowing)

    def test_invalid_writes_rejected_even_in_empty_outer_loop(self):
        for body in ('value+=1;', 'value-=0.5;', 'value+=true;', 'value+=missing;',
                     'value*=uint[4](2);', 'value[0]="1";', 'value=measure q;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; qubit q; array[angle[4],2] a; '
                        'for int i in [1:0] {for angle[4] value in a {' + body + '}}')

    def test_nested_iterator_and_outer_integer_shadowing(self):
        convert('OPENQASM 3; int[8] value=7; array[angle[4],2] a={0.0,0.5}; '
                'for angle[8] value in a {if (true) {value+=angle[4]("0001");} '
                'for angle[4] value in a {value-=angle[8]("00000001");} '
                'value-=angle[4]("0001");} value=1;')


if __name__ == '__main__':
    unittest.main()
