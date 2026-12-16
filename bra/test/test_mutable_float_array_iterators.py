"""Plain assignment to float array loop iterators (#830)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class MutableFloatArrayIteratorTests(unittest.TestCase):
    def test_plain_assignment_and_cleanup(self):
        prefix = 'array[float[32],3] values={1.0,2.0,3.0}; int first=0; float total=0.0; '
        for source in ('values', 'values[0:1]', 'values[first:1]'):
            for iterator in ('float', 'float[32]', 'float[64]'):
                with self.subTest(source=source, iterator=iterator):
                    program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + prefix +
                        f'for {iterator} value in {source} {{total+=value; value=2.5; total+=value;}}')
                    converter = qasm2qcx.QASM2QCXConverter(program)
                    converter.visit(program)
                    self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_plain_assignment_sources_match_scalar_float(self):
        for source in ('1', 'uint[4](1)', '1.5', 'true', 'bit(true)', 'float(1.0im)'):
            with self.subTest(source=source):
                convert('OPENQASM 3; array[float,1] a={1.0}; '
                        f'for float value in a {{value={source};}}')

    def test_outer_integer_and_nested_iterator_shadowing(self):
        convert('OPENQASM 3; int[8] value=3; array[float,2] a={1.0,2.0}; '
                'for float value in a {if (true) {value=1.5;} '
                'for float value in a {value=3.5;} value=2.5;} value=1;')

    def test_invalid_assignments_rejected_even_in_empty_outer_loop(self):
        for body in ('value=1.0im;', 'value=missing;', 'value+=1.0im;',
                     'value**=2.0;', 'value%=2.0;', 'value=measure q;', 'value=flag;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; qubit q; bit flag; array[float,2] a; '
                        'for int i in [1:0] {for float value in a {' + body + '}}')

    def test_compound_operators_on_all_array_paths(self):
        prefix = 'OPENQASM 3; array[float,3] a={1.0,2.0,3.0}; int first=0; '
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for op in ('+=', '-=', '*=', '/='):
                with self.subTest(source=source, op=op):
                    convert(prefix + f'for float value in {source} {{value {op} 0.5;}}')

    def test_failed_body_restores_caller_storage_and_bindings(self):
        program = qasm2qcx.openqasm3.parse('OPENQASM 3; array[float,2] a={1.0,2.0};')
        converter = qasm2qcx.QASM2QCXConverter(program)
        converter.visit(program)
        caller = converter._QASM2QCXConverter__add_new_temporary_variable(qasm2qcx.ValueType.INT)
        loop = qasm2qcx.openqasm3.parse(
            'OPENQASM 3; for float value in a {value=a[3];}').statements[0]
        with self.assertRaises(qasm2qcx.QASM2QCXError):
            converter.visit(loop)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, {caller})
        self.assertEqual(converter._QASM2QCXConverter__loop_bindings, [])
        self.assertEqual(converter._QASM2QCXConverter__loop_contexts, [])


if __name__ == '__main__':
    unittest.main()
