"""UINT scaling assignment to angle array iterators (#840)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class AngleIteratorScalingTests(unittest.TestCase):
    def test_supported_assignments_and_cleanup(self):
        prefix = ('array[angle[4],2] a={0.0,0.5}; int first=0; '
                  'uint[4] factor=2; array[uint[4],2] factors={1,2}; ')
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for body in ('value*=factor;', 'value/=factor;', 'value*=factors[first];',
                         'value/=uint[4](bit[4](value));'):
                with self.subTest(source=source, body=body):
                    program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + prefix +
                        f'for angle[4] value in {source} {{{body}}}')
                    converter = qasm2qcx.QASM2QCXConverter(program)
                    converter.visit(program)
                    self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_sized_unsized_and_native_width_factors(self):
        native = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
        prefix = 'OPENQASM 3; array[angle[4],1] a={0.0}; '
        for iterator, declaration in ((f'angle[{native}]', 'uint factor=2;'),
                                      ('angle', f'uint[{native}] factor=2;'),
                                      ('angle[8]', 'uint[8] factor=2;')):
            for operator in ('*=', '/='):
                with self.subTest(iterator=iterator, declaration=declaration, operator=operator):
                    convert(prefix + declaration + f'for {iterator} value in a {{value{operator}factor;}}')

    def test_invalid_factors_and_unsupported_writes_in_empty_loop(self):
        prefix = ('OPENQASM 3; qubit q; array[angle[4],1] a={0.0}; angle[4] other=0.0; '
                  'uint[4] factor=2; uint[8] wide=2; int n=2; ')
        bodies = ('value*=wide;', 'value/=wide;', 'value*=n;', 'value/=other;',
                  'value*=factor+1;', 'value*=0.5;', 'value/=missing;',
                  'value&=angle[4]("0011");', 'value[0]="1";', 'value=measure q;')
        for body in bodies:
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + 'for int i in [1:0] {for angle[4] value in a {' + body + '}}')

    def test_reached_and_skipped_zero_divisors_convert_to_runtime_checks(self):
        prefix = 'OPENQASM 3; array[angle[4],1] a={0.0}; '
        for body in ('value/=uint[4](0);', 'if(false) {value/=uint[4](0);}'):
            with self.subTest(body=body):
                lines = convert(prefix + 'for angle[4] value in a {' + body + '}')
                self.assertTrue(any(' /= ' in line for line in lines))

    def test_nested_iterator_and_outer_integer_shadowing(self):
        convert('OPENQASM 3; int[8] value=7; array[angle[4],2] a={0.0,0.5}; '
                'for angle[8] value in a {if(true) {value*=uint[8](2);} '
                'for angle[4] value in a {value/=uint[4](2);} '
                'value/=uint[8](2);} value=1;')


if __name__ == '__main__':
    unittest.main()
