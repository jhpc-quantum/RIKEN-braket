"""Plain assignment to angle array loop iterators (#836)."""

import unittest
from unittest.mock import patch

from test_qasm2qcx import convert, qasm2qcx


class MutableAngleArrayIteratorTests(unittest.TestCase):
    def test_plain_assignment_and_cleanup(self):
        prefix = ('array[angle[4],3] phases={0.0,0.5,1.0}; int first=0; '
                  'angle[8] wide=angle[8]("10101010"); ')
        for source in ('phases', 'phases[0:1]', 'phases[first:1]'):
            for iterator in ('angle[4]', 'angle[8]', 'angle'):
                for expression in ('wide', '0.5', 'value'):
                    with self.subTest(source=source, iterator=iterator, expression=expression):
                        program = qasm2qcx.openqasm3.parse('OPENQASM 3; ' + prefix +
                            f'for {iterator} value in {source} {{value={expression};}}')
                        converter = qasm2qcx.QASM2QCXConverter(program)
                        converter.visit(program)
                        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, set())

    def test_sources_and_width_conversion(self):
        prefix = ('OPENQASM 3; array[angle[4],1] a={0.0}; '
                  'angle[4] narrow=angle[4]("0011"); angle[8] wide=0.0; float f=0.5; bit[4] bits="1010"; ')
        for source in ('narrow', 'wide', '0.5', 'pi', 'f', 'angle[4](bits)'):
            with self.subTest(source=source):
                convert(prefix + f'for angle[8] value in a {{value={source};}}')
        lines = convert(prefix + 'for angle[8] value in a {value=narrow;}')
        self.assertTrue(any(' <<= 4' in line for line in lines))
        lines = convert(prefix + 'for angle[4] value in a {value=wide;}')
        self.assertTrue(any(' >>= 4' in line for line in lines))

    def test_outer_integer_and_nested_iterator_shadowing(self):
        convert('OPENQASM 3; int[8] value=3; array[angle[4],2] a={0.0,0.5}; '
                'for angle[8] value in a {if (true) {value=0.5;} '
                'for angle[4] value in a {value=0.0;} value=angle[4]("0011");} value=1;')

    def test_invalid_assignments_rejected_even_in_empty_outer_loop(self):
        for body in ('value=missing;', 'value=1;', 'value=true;', 'value=1.0im;',
                     'value&=angle[4]("0011");', 'value[0]="1";', 'value=measure q;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; qubit q; array[angle[4],2] a; '
                        'for int i in [1:0] {for angle[4] value in a {' + body + '}}')

    def test_failed_body_restores_caller_storage_and_bindings(self):
        program = qasm2qcx.openqasm3.parse('OPENQASM 3; array[angle[4],2] a={0.0,0.5};')
        converter = qasm2qcx.QASM2QCXConverter(program)
        converter.visit(program)
        caller = converter._QASM2QCXConverter__add_new_temporary_variable(qasm2qcx.ValueType.INT)
        loop = qasm2qcx.openqasm3.parse(
            'OPENQASM 3; for angle[4] value in a {value=a[3];}').statements[0]
        with self.assertRaises(qasm2qcx.QASM2QCXError):
            converter.visit(loop)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, {caller})
        self.assertEqual(converter._QASM2QCXConverter__loop_bindings, [])
        self.assertEqual(converter._QASM2QCXConverter__loop_contexts, [])

    def test_nested_control_and_shadowed_iterators(self):
        bodies = ('if(value==angle[4]("0001")) {value=0.0;} else {value=0.5;}',
                  'while(value==angle[4]("0001")) {value=0.0;}',
                  'for int j in [0:1] {value=0.5;}',
                  'for angle[4] value in a {value=0.5;} value=0.0;',
                  '{value=0.5;}',
                  'switch (int(popcount(value))) {case 0 {value=0.5;} default {value=0.0;}}')
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for body in bodies:
                with self.subTest(source=source, body=body):
                    convert('OPENQASM 3.1; array[angle[4],2] a={0.0,0.5}; int first=0; '
                            f'for angle[4] value in {source} {{{body}}}')

    def test_failed_emission_preserves_caller_storage(self):
        program = qasm2qcx.openqasm3.parse('OPENQASM 3; array[angle[4],2] a={0.0,0.5};')
        converter = qasm2qcx.QASM2QCXConverter(program)
        converter.visit(program)
        caller = converter._QASM2QCXConverter__add_new_temporary_variable(qasm2qcx.ValueType.INT)
        loop = qasm2qcx.openqasm3.parse(
            'OPENQASM 3; for angle[4] value in a {value=0.5;}').statements[0]
        with patch.object(converter, '_QASM2QCXConverter__emit_angle_copy',
                          side_effect=RuntimeError('angle assignment emission failed')):
            with self.assertRaisesRegex(RuntimeError, 'angle assignment emission failed'):
                converter.visit(loop)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, {caller})
        self.assertEqual(converter._QASM2QCXConverter__loop_bindings, [])
        self.assertEqual(converter._QASM2QCXConverter__loop_contexts, [])


if __name__ == '__main__':
    unittest.main()
