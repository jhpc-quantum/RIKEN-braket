"""Plain assignment to complex array loop iterators (#832)."""

import unittest

from test_qasm2qcx import convert, qasm2qcx


class MutableComplexArrayIteratorTests(unittest.TestCase):
    def test_plain_assignment_and_cleanup(self):
        prefix = 'array[complex[float[32]],3] values={1.0im,2.0im,3.0im}; int first=0; complex total=0; '
        for source in ('values', 'values[0:1]', 'values[first:1]'):
            for iterator in ('complex', 'complex[float[32]]', 'complex[float[64]]'):
                with self.subTest(source=source, iterator=iterator):
                    program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + prefix +
                        f'for {iterator} value in {source} {{total+=value; value=1.0+2.0im; total+=value;}}')
                    converter = qasm2qcx.QASM2QCXConverter(program)
                    converter.visit(program)
                    self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_plain_assignment_sources_match_scalar_complex(self):
        for source in ('1', 'uint[4](1)', '1.5', 'true', 'bit(true)',
                       '1.0im', '1.0+2.0im', 'complex(2)', 'flag'):
            with self.subTest(source=source):
                convert('OPENQASM 3; bit flag; array[complex,1] a={1.0im}; '
                        f'for complex value in a {{value={source};}}')

    def test_outer_integer_and_nested_iterator_shadowing(self):
        convert('OPENQASM 3; int[8] value=3; array[complex,2] a={1.0im,2.0im}; '
                'for complex value in a {if (true) {value=1.0+1.0im;} '
                'for complex value in a {value=3.0im;} value=2.0im;} value=1;')

    def test_invalid_assignments_rejected_even_in_empty_outer_loop(self):
        for body in ('value=missing;', 'value**=2.0;', 'value%=2.0;', 'value+=phase;',
                     'value=measure q;', 'value=phase;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; qubit q; angle[4] phase; array[complex,2] a; '
                        'for int i in [1:0] {for complex value in a {' + body + '}}')

    def test_compound_operators_on_all_array_paths(self):
        prefix = 'OPENQASM 3; array[complex,3] a={1.0im,2.0im,3.0im}; int first=0; '
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for op in ('+=', '-=', '*=', '/='):
                with self.subTest(source=source, op=op):
                    convert(prefix + f'for complex value in {source} {{value {op} (1.0+1.0im);}}')

    def test_failed_body_restores_caller_storage_and_bindings(self):
        program = qasm2qcx.openqasm3.parse('OPENQASM 3; array[complex,2] a={1.0im,2.0im};')
        converter = qasm2qcx.QASM2QCXConverter(program)
        converter.visit(program)
        caller = converter._QASM2QCXConverter__add_new_temporary_variable(qasm2qcx.ValueType.INT)
        loop = qasm2qcx.openqasm3.parse(
            'OPENQASM 3; for complex value in a {value=a[3];}').statements[0]
        with self.assertRaises(qasm2qcx.QASM2QCXError):
            converter.visit(loop)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, {caller})
        self.assertEqual(converter._QASM2QCXConverter__loop_bindings, [])
        self.assertEqual(converter._QASM2QCXConverter__loop_contexts, [])


if __name__ == '__main__':
    unittest.main()
