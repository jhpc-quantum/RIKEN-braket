"""Plain assignment to Boolean array loop iterators (#834)."""

import unittest
from unittest.mock import patch

from test_qasm2qcx import convert, qasm2qcx


class MutableBoolArrayIteratorTests(unittest.TestCase):
    def test_plain_assignment_and_cleanup(self):
        prefix = 'array[bool,3] values={true,false,true}; int first=0; int count=0; '
        for source in ('values', 'values[0:1]', 'values[first:1]'):
            with self.subTest(source=source):
                program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + prefix +
                    f'for bool value in {source} {{if(value) {{count+=1;}} value=!value; if(value) {{count+=1;}}}}')
                converter = qasm2qcx.QASM2QCXConverter(program)
                converter.visit(program)
                self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_assignment_sources_match_scalar_boolean(self):
        prefix = ('OPENQASM 3; bit flag; int n=1; const int N=1; '
                  'array[bool,1] a={true}; ')
        for source in ('true', 'false', '0', '1', '1+0', '2-1', 'int(1)', 'uint(1)', 'N',
                       'bit(true)', 'flag', 'bool(2)', 'n>0', 'true && bool(n)', '!value'):
            with self.subTest(source=source):
                convert(prefix + f'for bool value in a {{value={source};}}')

    def test_outer_integer_and_nested_iterator_shadowing(self):
        convert('OPENQASM 3; int[8] value=3; array[bool,2] a={true,false}; '
                'for bool value in a {if (value) {value=false;} '
                'for bool value in a {value=!value;} value=true;} value=1;')

    def test_invalid_assignments_rejected_even_in_empty_outer_loop(self):
        for body in ('value=2;', 'value=-1;', 'value=n;', 'value=0.0;', 'value=1.0im;',
                     'value=missing;', 'value+=1;', 'value=measure q;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; qubit q; int n=1; array[bool,2] a; '
                        'for int i in [1:0] {for bool value in a {' + body + '}}')

    def test_short_circuit_validates_names(self):
        prefix = 'OPENQASM 3; array[bool,1] a={true}; '
        for expression in ('false && bool(1/0)', 'true || bool(1/0)'):
            with self.subTest(expression=expression):
                convert(prefix + f'for bool value in a {{value={expression};}}')
        for expression in ('false && bool(missing)', 'true || bool(missing)'):
            with self.subTest(expression=expression), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + f'for bool value in a {{value={expression};}}')

    def test_nested_control_and_shadowed_iterators(self):
        bodies = ('if(value) {value=false;} else {value=true;}',
                  'while(value) {value=false;}',
                  'for int j in [0:1] {value=!value;}',
                  'for bool value in a {value=!value;} value=false;',
                  '{value=!value;}',
                  'switch (int(value)) {case 0 {value=true;} default {value=false;}}')
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for body in bodies:
                with self.subTest(source=source, body=body):
                    convert('OPENQASM 3.1; array[bool,2] a={true,false}; int first=0; '
                            f'for bool value in {source} {{{body}}}')

    def test_failed_emission_preserves_caller_storage(self):
        program = qasm2qcx.openqasm3.parse('OPENQASM 3; array[bool,2] a={true,false};')
        converter = qasm2qcx.QASM2QCXConverter(program)
        converter.visit(program)
        caller = converter._QASM2QCXConverter__add_new_temporary_variable(qasm2qcx.ValueType.INT)
        loop = qasm2qcx.openqasm3.parse(
            'OPENQASM 3; for bool value in a {value=!value;}').statements[0]
        with patch.object(converter, '_QASM2QCXConverter__emit_assignment',
                          side_effect=RuntimeError('assignment emission failed')):
            with self.assertRaisesRegex(RuntimeError, 'assignment emission failed'):
                converter.visit(loop)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, {caller})
        self.assertEqual(converter._QASM2QCXConverter__loop_bindings, [])
        self.assertEqual(converter._QASM2QCXConverter__loop_contexts, [])

    def test_failed_body_restores_caller_storage_and_bindings(self):
        program = qasm2qcx.openqasm3.parse('OPENQASM 3; array[bool,2] a={true,false};')
        converter = qasm2qcx.QASM2QCXConverter(program)
        converter.visit(program)
        caller = converter._QASM2QCXConverter__add_new_temporary_variable(qasm2qcx.ValueType.INT)
        loop = qasm2qcx.openqasm3.parse(
            'OPENQASM 3; for bool value in a {value=a[3];}').statements[0]
        with self.assertRaises(qasm2qcx.QASM2QCXError):
            converter.visit(loop)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, {caller})
        self.assertEqual(converter._QASM2QCXConverter__loop_bindings, [])
        self.assertEqual(converter._QASM2QCXConverter__loop_contexts, [])


if __name__ == '__main__':
    unittest.main()
