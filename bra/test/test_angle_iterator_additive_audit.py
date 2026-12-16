"""Characterize additive angle iterator assignments before #838."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class AngleIteratorAdditiveAuditTests(unittest.TestCase):
    def test_scalar_additive_assignments_and_self_reference_convert(self):
        prefix = ('OPENQASM 3; angle[4] value=angle[4]("0011"); '
                  'angle[8] fine=angle[8]("00000001"); ')
        for body in ('value+=value;', 'value-=value;', 'value+=fine;',
                     'value-=fine;', 'value+=fine-angle[8](value);'):
            with self.subTest(body=body):
                convert(prefix + body)

    def test_scalar_mixed_width_arithmetic_precedes_narrowing(self):
        lines = convert('OPENQASM 3; angle[4] value=0.0; '
                        'angle[8] fine=angle[8]("00000001"); value-=fine;')
        subtraction = next(i for i, line in enumerate(lines) if ' -= ' in line)
        narrowing = next(i for i, line in enumerate(lines) if ' >>= 4' in line)
        self.assertLess(subtraction, narrowing)

    def test_scalar_invalid_additive_sources_are_rejected(self):
        prefix = 'OPENQASM 3; angle[4] value=0.0; uint[4] u=1; '
        for body in ('value+=u;', 'value-=1;', 'value+=0.5;', 'value-=true;', 'value+=missing;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + body)

    def test_plain_iterator_assignments_still_convert(self):
        prefix = 'OPENQASM 3; array[angle[4],2] a={0.0,0.5}; int first=0; '
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            with self.subTest(source=source):
                convert(prefix + f'for angle[8] value in {source} {{value=angle[4]("0011");}}')

    def test_additive_iterator_writes_currently_rejected(self):
        prefix = ('OPENQASM 3; array[angle[4],2] a={0.0,0.5}; '
                  'int first=0; angle[8] fine=angle[8]("00000001"); ')
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for body in ('value+=fine;', 'value-=fine;', 'value+=value;',
                         'if(false) {value-=fine;}'):
                with self.subTest(source=source, body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + f'for angle[4] value in {source} {{{body}}}')

    def test_additive_iterator_writes_rejected_in_empty_outer_loop(self):
        for body in ('value+=angle[4]("0001");', 'value-=angle[8]("00000001");'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; array[angle[4],1] a={0.0}; '
                        f'for int i in [1:0] {{for angle[4] value in a {{{body}}}}}')


if __name__ == '__main__':
    unittest.main()
