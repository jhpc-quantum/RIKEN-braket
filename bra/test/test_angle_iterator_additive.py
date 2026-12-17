"""Additive compound assignment to angle array iterators (#838)."""

import unittest
from unittest.mock import patch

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
                     'value&=angle[4]("0011");', 'value[0]="1";', 'value=measure q;'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert('OPENQASM 3; qubit q; array[angle[4],2] a; '
                        'for int i in [1:0] {for angle[4] value in a {' + body + '}}')

    def test_nested_iterator_and_outer_integer_shadowing(self):
        convert('OPENQASM 3; int[8] value=7; array[angle[4],2] a={0.0,0.5}; '
                'for angle[8] value in a {if (true) {value+=angle[4]("0001");} '
                'for angle[4] value in a {value-=angle[8]("00000001");} '
                'value-=angle[4]("0001");} value=1;')

    def test_nested_control_and_shadowed_iterators(self):
        bodies = ('if(value==angle[4]("0001")) {value+=step;} else {value-=step;}',
                  'while(value==angle[4]("0001")) {value+=step;}',
                  'for int j in [0:1] {value-=step;}',
                  'for angle[4] value in a {value+=step;} value-=step;',
                  '{value+=step;}',
                  'switch (int(popcount(value))) {case 0 {value+=step;} default {value-=step;}}')
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for body in bodies:
                with self.subTest(source=source, body=body):
                    convert('OPENQASM 3.1; array[angle[4],2] a={0.0,0.5}; int first=0; '
                            'angle[8] step=angle[8]("00000001"); '
                            f'for angle[4] value in {source} {{{body}}}')

    def test_skipped_bodies_validate_types_without_evaluating_accesses(self):
        prefix = 'OPENQASM 3; array[angle[4],2] a={0.0,0.5}; int bad=9; '
        convert(prefix + 'for angle[4] value in a {if(false) {value+=a[bad];}}')
        for body in ('if(false) {value+=1.0;}', 'while(false) {value-=missing;}'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + 'for angle[4] value in a {' + body + '}')

    def test_failed_emission_preserves_caller_storage(self):
        program = qasm2qcx.openqasm3.parse('OPENQASM 3; array[angle[4],2] a={0.0,0.5};')
        converter = qasm2qcx.QASM2QCXConverter(program)
        converter.visit(program)
        caller = converter._QASM2QCXConverter__add_new_temporary_variable(qasm2qcx.ValueType.INT)
        loop = qasm2qcx.openqasm3.parse(
            'OPENQASM 3; for angle[4] value in a {value+=angle[4]("0001");}').statements[0]
        with patch.object(converter, '_QASM2QCXConverter__emit_angle_copy',
                          side_effect=RuntimeError('angle assignment emission failed')):
            with self.assertRaisesRegex(RuntimeError, 'angle assignment emission failed'):
                converter.visit(loop)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, {caller})
        self.assertEqual(converter._QASM2QCXConverter__loop_bindings, [])
        self.assertEqual(converter._QASM2QCXConverter__loop_contexts, [])


if __name__ == '__main__':
    unittest.main()
