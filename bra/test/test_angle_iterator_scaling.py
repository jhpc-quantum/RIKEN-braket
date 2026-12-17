"""UINT scaling assignment to angle array iterators (#840)."""

import unittest
from unittest.mock import patch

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

    def test_nested_control_and_shadowed_iterators(self):
        bodies = ('if(value==angle[4]("0001")) {value*=factor;} else {value/=factor;}',
                  'while(value==angle[4]("0001")) {value*=factor;}',
                  'for int j in [0:1] {value/=factor;}',
                  'for angle[4] value in a {value*=factor;} value/=factor;',
                  '{value*=factor;}',
                  'switch (int(popcount(value))) {case 0 {value*=factor;} default {value/=factor;}}')
        for source in ('a', 'a[0:1]', 'a[first:1]'):
            for body in bodies:
                with self.subTest(source=source, body=body):
                    convert('OPENQASM 3.1; array[angle[4],2] a={0.0,0.5}; int first=0; '
                            'uint[4] factor=2; '
                            f'for angle[4] value in {source} {{{body}}}')

    def test_division_captures_operands_before_writing_iterator(self):
        lines = convert('OPENQASM 3; array[angle[4],1] a={0.5}; uint[4] factor=2; '
                        'for angle[4] value in a {value/=factor;}')
        body = lines.index('@QASM2QCX_LOOP_0_BODY')
        iterator = lines[body + 1].split()[1]
        division = next(i for i in range(body + 1, len(lines)) if ' /= ' in lines[i])
        writeback = next(i for i in range(division + 1, len(lines))
                         if lines[i].startswith(f'LET {iterator} :='))
        self.assertTrue(any(line.endswith(f' := {iterator}') for line in lines[body + 2:division]))
        self.assertEqual(sum(line.endswith(' := FACTOR63') for line in lines[body + 2:division]), 1)
        self.assertGreater(writeback, division)
        self.assertFalse(any(line.startswith('LET A1:') for line in lines[body + 1:]))

    def test_skipped_bodies_validate_types_without_evaluating_accesses(self):
        prefix = ('OPENQASM 3; array[angle[4],2] a={0.0,0.5}; '
                  'array[uint[4],1] factors={2}; int bad=9; ')
        convert(prefix + 'for angle[4] value in a {if(false) {value/=factors[bad];}}')
        for body in ('if(false) {value*=uint[8](2);}', 'while(false) {value/=missing;}'):
            with self.subTest(body=body), self.assertRaises(qasm2qcx.QASM2QCXError):
                convert(prefix + 'for angle[4] value in a {' + body + '}')

    def test_failed_emission_preserves_caller_storage(self):
        program = qasm2qcx.openqasm3.parse('OPENQASM 3; array[angle[4],2] a={0.0,0.5};')
        converter = qasm2qcx.QASM2QCXConverter(program)
        converter.visit(program)
        caller = converter._QASM2QCXConverter__add_new_temporary_variable(qasm2qcx.ValueType.INT)
        loop = qasm2qcx.openqasm3.parse(
            'OPENQASM 3; for angle[4] value in a {value/=uint[4](2);}').statements[0]
        with patch.object(converter, '_QASM2QCXConverter__emit_angle_copy',
                          side_effect=RuntimeError('angle assignment emission failed')):
            with self.assertRaisesRegex(RuntimeError, 'angle assignment emission failed'):
                converter.visit(loop)
        self.assertEqual(converter._QASM2QCXConverter__used_temporary_variables, {caller})
        self.assertEqual(converter._QASM2QCXConverter__loop_bindings, [])
        self.assertEqual(converter._QASM2QCXConverter__loop_contexts, [])


if __name__ == '__main__':
    unittest.main()
