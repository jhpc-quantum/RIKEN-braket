"""Plain assignment to UINT array loop iterators (#828)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class MutableUintArrayIteratorTests(unittest.TestCase):
    def test_plain_assignment_and_cleanup(self):
        prefix = 'array[uint[4],3] values={1,2,3}; int first=0; uint[8] total=0; '
        for source in ('values', 'values[0:1]', 'values[first:1]'):
            for iterator in ('uint[4]', 'uint[8]', 'uint'):
                with self.subTest(source=source, iterator=iterator):
                    program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + prefix +
                        f'for {iterator} value in {source} {{total+=value; value=uint[8](255); total+=value;}}')
                    converter = qasm2qcx.QASM2QCXConverter(program)
                    converter.visit(program)
                    self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_nested_writes_and_shadowing(self):
        convert('OPENQASM 3; array[uint[4],2] a={1,2}; '
                'for uint[4] v in a {if (true) {v=uint[4](3);} '
                'for uint[4] v in a {v=uint[4](1);} v=uint[4](2);}')

    def test_invalid_values_and_compounds_rejected_in_empty_loops(self):
        for body in ('v=1.5;', 'v=missing;', 'v+=1.5;', 'v<<=true;',
                     'v&=true;', 'v**=true;', 'v=measure q;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; qubit q; array[uint[4],2] a; '
                        'for int i in [1:0] {for uint[4] v in a {' + body + '}}')

    def test_compound_operators_on_all_array_paths(self):
        prefix = 'OPENQASM 3; array[uint[4],3] a={1,2,3}; int first=0; '
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for op in ('+=', '-=', '*=', '/=', '%=', '**=', '&=', '|=', '^=', '<<=', '>>='):
                with self.subTest(source=source, op=op):
                    convert(prefix + f'for uint[4] v in {source} {{v {op} uint[4](1);}}')

    def test_failed_body_restores_caller_temporaries_and_bindings(self):
        program = qasm2qcx.openqasm3.parse('OPENQASM 3; array[uint[4],2] a={1,2};')
        converter = qasm2qcx.QASM2QCXConverter(program)
        converter.visit(program)
        caller = converter._QASM2QCXConverter__add_new_temporary_variable(qasm2qcx.ValueType.INT)
        loop = qasm2qcx.openqasm3.parse(
            'OPENQASM 3; for uint[4] v in a {v=uint[4](a[3]);}').statements[0]
        with self.assertRaises(qasm2qcx.QASM2QCXError):
            converter.visit(loop)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, {caller})
        self.assertEqual(converter._QASM2QCXConverter__loop_bindings, [])
        self.assertEqual(converter._QASM2QCXConverter__loop_contexts, [])


if __name__ == '__main__':
    unittest.main()
