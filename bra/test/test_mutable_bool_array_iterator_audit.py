"""Characterize Boolean iterator assignment before implementing #834."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class MutableBoolArrayIteratorAuditTests(unittest.TestCase):
    def test_existing_scalar_boolean_assignment_sources(self):
        prefix = 'OPENQASM 3; bool value=false; bit flag; int n=1; const int N=1; '
        for source in ('true', 'false', '0', '1', '1+0', '2-1', 'int(1)',
                       'uint(1)', 'N', 'bit(true)', 'flag', 'bool(2)',
                       'n>0', 'true && bool(n)'):
            with self.subTest(source=source):
                convert(prefix + f'value={source};')
        for source in ('2', '-1', 'n', '0.0', '1.0im', 'missing'):
            with self.subTest(source=source), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + f'value={source};')

    def test_scalar_short_circuit_still_validates_names(self):
        for expression in ('false && bool(1/0)', 'true || bool(1/0)'):
            with self.subTest(expression=expression):
                convert('OPENQASM 3; bool value; value=' + expression + ';')
        for expression in ('false && bool(missing)', 'true || bool(missing)'):
            with self.subTest(expression=expression), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; bool value; value=' + expression + ';')

    def test_scalar_boolean_compound_assignments_rejected(self):
        for operator in ('+=', '-=', '*=', '/=', '%=', '**=', '&=', '|=', '^=', '<<=', '>>='):
            with self.subTest(operator=operator), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(f'OPENQASM 3; bool value=true; value {operator} false;')

    def test_array_iterator_reads_convert(self):
        prefix = 'OPENQASM 3; array[bool,3] values={true,false,true}; int first=0; int count=0; '
        for source in ('values', 'values[0:1]', 'values[first:1]'):
            with self.subTest(source=source):
                convert(prefix + f'for bool value in {source} {{if(value) {{count+=1;}}}}')

    def test_iterator_writes_currently_rejected(self):
        prefix = 'OPENQASM 3; array[bool,3] values={true,false,true}; int first=0; '
        for source in ('values', 'values[0:1]', 'values[first:1]'):
            for body in ('value=false;', 'value=!value;', 'if(false) {value=true;}'):
                with self.subTest(source=source, body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                    convert(prefix + f'for bool value in {source} {{{body}}}')

    def test_boolean_range_and_set_iterators_remain_unsupported(self):
        for source in ('[0:1]', '{true,false}'):
            with self.subTest(source=source), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(f'OPENQASM 3; for bool value in {source} {{}}')


if __name__ == '__main__':
    unittest.main()
