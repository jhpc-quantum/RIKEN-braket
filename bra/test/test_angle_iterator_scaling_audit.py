"""Characterize angle iterator scaling assignments before #840."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class AngleIteratorScalingAuditTests(unittest.TestCase):
    def test_scalar_scaling_and_self_reference_convert(self):
        prefix = ('OPENQASM 3; angle[4] value=angle[4]("0111"); '
                  'uint[4] factor=2; array[uint[4],2] factors={1,2}; int i=0; ')
        for body in ('value*=factor;', 'value/=factor;', 'value*=factors[i];',
                     'value/=factors[i];', 'value*=uint[4](bit[4](value));',
                     'value/=uint[4](bit[4](value));'):
            with self.subTest(body=body):
                convert(prefix + body)

    def test_native_width_sized_and_unsized_factors_match(self):
        native = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
        for declaration, body in ((f'angle[{native}] value=0.0; uint factor=2;', 'value*=factor;'),
                                  (f'angle value=0.0; uint[{native}] factor=2;', 'value/=factor;')):
            with self.subTest(declaration=declaration):
                convert('OPENQASM 3; ' + declaration + body)

    def test_scalar_invalid_scaling_is_rejected(self):
        prefix = ('OPENQASM 3; angle[4] value=0.0; angle[4] other=0.5; '
                  'uint[8] wide=2; int n=2; ')
        for body in ('value*=wide;', 'value/=wide;', 'value*=n;', 'value/=other;',
                     'value*=0.5;', 'value/=missing;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + body)

    def test_scalar_zero_division_is_deferred_in_executable_paths(self):
        prefix = 'OPENQASM 3; angle[4] value=0.0; '
        for body in ('value/=uint[4](0);', 'if(false) {value/=uint[4](0);}'):
            with self.subTest(body=body):
                self.assertTrue(any(' /= ' in line for line in convert(prefix + body)))
        with self.assertRaises(qasm2qcx.ZeroDivisorException):
            convert('OPENQASM 3; const angle[4] A=angle[4]("0100")/uint[4](0);')

    def test_existing_iterator_assignments_convert(self):
        prefix = 'OPENQASM 3; array[angle[4],2] a={0.0,0.5}; int first=0; '
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            with self.subTest(source=source):
                convert(prefix + f'for angle[4] value in {source} {{value+=angle[4]("0001");}}')

    def test_iterator_scaling_currently_rejected(self):
        prefix = 'OPENQASM 3; array[angle[4],2] a={0.0,0.5}; int first=0; uint[4] factor=2; '
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for body in ('value*=factor;', 'value/=factor;', 'value*=uint[4](bit[4](value));',
                         'if(false) {value/=factor;}'):
                with self.subTest(source=source, body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + f'for angle[4] value in {source} {{{body}}}')

    def test_iterator_scaling_rejected_in_empty_outer_loop(self):
        for body in ('value*=uint[4](2);', 'value/=uint[4](2);'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; array[angle[4],1] a={0.0}; '
                        f'for int i in [1:0] {{for angle[4] value in a {{{body}}}}}')


if __name__ == '__main__':
    unittest.main()
