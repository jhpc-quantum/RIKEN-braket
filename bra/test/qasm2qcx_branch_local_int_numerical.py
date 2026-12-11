#!/usr/bin/env python3
"""Execute supported OpenQASM block-local declarations with bra."""

import argparse
import importlib.util
import math
import pathlib
import resource
import subprocess

from qasm2qcx_inverse_numerical import check_amplitudes


path = pathlib.Path(__file__).parents[1] / 'qcx' / 'qasm2qcx.py'
spec = importlib.util.spec_from_file_location('qasm2qcx', path)
qasm2qcx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qasm2qcx)


def run(bra, source):
    lines = qasm2qcx.convert(source) + ['PRINTLN R1', 'PRINTLN X1']
    return subprocess.run([str(bra)], input='\n'.join(lines) + '\n',
                          text=True, capture_output=True, timeout=30)


def check_output(bra, source, expected):
    result = run(bra, source)
    if result.returncode or result.stdout.splitlines() != expected:
        raise RuntimeError(f'Expected {expected}, got {result}')


def check_anonymous_blocks(bra):
    check_output(bra, '''OPENQASM 3.0; int x = 4; int r = 0;
        {
            int x = x + 1;
            r = x;
            { int x = x + 2; r += x; }
            r += x;
        }
        r += x;
        if (true) { { int x = x + 3; r += x; } r += x; }''', ['32', '4'])

    for selected in ('false', 'true'):
        source = f'''OPENQASM 3.0; int x = 4; int r = 7; int zero = 0;
            if ({selected}) {{ {{ int x = 1 / zero; r = x; }} }}'''
        if selected == 'false':
            check_output(bra, source, ['7', '4'])
        else:
            result = run(bra, source)
            if result.returncode == 0 or 'integer division by zero' not in result.stderr or result.stdout:
                raise RuntimeError(f'Reached anonymous-block initializer did not report division by zero: {result}')

    prefix = 'OPENQASM 3.0; int x = 7; int r = 0; int last = 4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            {{
                if (i == 0) {{ continue; }}
                if (i == 3) {{ break; }}
                int x = x + i + 12 / (i * (3 - i));
                r = r * 100 + x;
                x = 99;
            }}
        }}''', ['1415', '7'])

    check_output(bra, '''OPENQASM 3.0; int x = 4; int r = 0;
        for int outer in [0:1] {
            {
                for int inner in [0:2] {
                    { if (inner == 0) { continue; } int x = x + outer + inner; r += x; break; }
                }
            }
            r += x;
        }''', ['19', '4'])


def check_boolean_locals(bra):
    check_output(bra, '''OPENQASM 3.0; bool x = false; bit source = 1; int count = 2; int r = 0;
        if (count > 0) {
            bool x = !x && count > 0;
            if (x) { r += 10; }
            {
                bool x = !x;
                if (!x) { r += 2; }
                x = source;
                if (x) { r += 3; }
            }
            if (x) { r += 4; }
        }
        if (!x) { r += 1; }''', ['20', '0'])

    for selector, expected in ((1, '7'), (2, None), (3, '9')):
        source = f'''OPENQASM 3.1; int selector = {selector}; bool x = false; int r = 0; int zero = 0;
            switch (selector) {{
                case 1 {{ bool x = selector == 1; if (x) {{ r = 7; }} }}
                case 2 {{ bool x = 1 / zero > 0; r = int(x); }}
                default {{ bool x = 1; if (x) {{ r = 9; }} }}
            }}'''
        if expected is None:
            result = run(bra, source)
            if result.returncode == 0 or 'integer division by zero' not in result.stderr or result.stdout:
                raise RuntimeError(f'Reached Boolean initializer did not report division by zero: {result}')
        else:
            check_output(bra, source, [expected, '0'])

    prefix = 'OPENQASM 3.0; bool x = false; int r = 0; int last = 4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            bool x = 12 / (i * (4 - i)) > 0 && !x && i != 2;
            r = r * 10 + int(x);
            x = false;
        }}''', ['101', '0'])

    check_output(bra, '''OPENQASM 3.0; bool x = true; int r = 0;
        bit[3] flags = "101"; int first = 0; int last = 2;
        for bit item in flags[first:last] {
            bool x = item;
            if (x) { r += 1; }
            x = false;
        }''', ['2', '1'])


def check_bit_locals(bra):
    for selector, expected in ((0, '11'), (1, '12'), (2, '20')):
        check_output(bra, f'''OPENQASM 3.1; bit x = 1; int r = 0; int selector = {selector};
            if (selector < 2) {{
                bit x = !x;
                switch (selector) {{
                    case 0 {{ bit x = !x; if (x) {{ r += 10; }} }}
                    default {{ bit x = true; r += int(x) * 11; }}
                }}
                r += int(x);
            }} else {{
                {{ bit x = 0; r = 19 + int(x); }}
            }}
            r += int(x);''', [expected, '1'])

    source = '''OPENQASM 3.0; bit x = 1; int r = 7; int bad = 2; bit[2] flags = "11";
        if (REACHED) { { bit x = flags[bad]; r = int(x); } }'''
    check_output(bra, source.replace('REACHED', 'false'), ['7', '1'])
    result = run(bra, source.replace('REACHED', 'true'))
    if result.returncode == 0 or 'assertion_error' not in result.stderr or result.stdout:
        raise RuntimeError(f'Reached scalar-bit initializer did not report an invalid index: {result}')

    prefix = '''OPENQASM 3.0; bit x = 1; int r = 0; int last = 4;
        bit[2] flags = "11"; array[int, 5] positions = {99, 0, 0, 1, 99};'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            int index = positions[i];
            bit x = flags[index];
            flags[0] = false;
            r = r * 10 + int(x);
            x = false;
        }}''', ['101', '1'])


def check_measurement_locals(bra):
    for preparation, expected in (('', '3'), ('U(pi, 0, pi) q;', '4')):
        check_output(bra, f'''OPENQASM 3.1; qubit q; {preparation}
            bit x = 1; int r = 0; int selector = 1;
            switch (selector) {{
                case 1 {{
                    {{
                        bit x = measure q;
                        if (x) {{ r = 3; }} else {{ r = 2; }}
                    }}
                }}
                default {{ r = 99; }}
            }}
            r += int(x);''', [expected, '1'])

    prefix = 'OPENQASM 3.0; qubit q; bit x = 1; int r = 0; int last = 2; '
    for header, update in (('for int i in [0:2]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            reset q;
            if (i == 1) {{ U(pi, 0, pi) q; }}
            bit x = measure q;
            r = r * 10 + int(x);
            x = true;
        }}''', ['10', '1'])

    prefix = 'qubit q; h q; s q; bool reached = false; int last = 1; '
    amplitude = 1 / math.sqrt(2)
    for body in (
            'if (reached) { { bit outcome = measure q; } }',
            'for int i in [0:1] { continue; bit outcome = measure q; }',
            'for int i in [0:last] { break; bit outcome = measure q; }',
            'while (true) { { break; bit outcome = measure q; } }',
            'for int i in [1:0] { bit outcome = measure q; }'):
        check_amplitudes(bra, prefix + body, [amplitude, 1j * amplitude])


def check_bit_register_locals(bra):
    for selector, expected in ((0, '513'), (1, '1'), (2, '6')):
        check_output(bra, f'''OPENQASM 3.1; bit[3] flags = "110";
            int x = 0; int r = 0; int selector = {selector};
            if (selector < 2) {{
                switch (selector) {{
                    case 0 {{
                        bit[3] flags = "101";
                        r = int(uint[3](flags));
                        {{
                            bit[1] flags = "1";
                            if (flags == "1") {{ r = r * 10 + 1; }}
                            flags[0] = false;
                        }}
                        flags[2] = false;
                        flags[1] = true;
                        r = r * 10 + int(uint[3](flags));
                    }}
                    default {{
                        bit[1] flags = "1";
                        for bit value in flags {{ r += int(value); }}
                    }}
                }}
            }} else {{ r = int(uint[3](flags)); }}
            x = int(uint[3](flags));''', [expected, '6'])

    prefix = '''OPENQASM 3.0; const int width = 3; bit[width] flags = "110";
        int x = 0; int r = 0; int last = 4;'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            bit[width] flags = "101";
            r = r * 10 + int(uint[3](flags));
            flags = "010";
            r = r * 10 + int(uint[3](flags));
        }}
        x = int(uint[3](flags));''', ['525252', '6'])


def check_bit_register_copy_initializers(bra):
    check_output(bra, '''OPENQASM 3.1; bit[1] flags = "1";
        int x = 0; int r = 0; int selector = 0;
        switch (selector) {
            case 0 {
                bit[1] flags = flags;
                if (flags == "1") { r = 2; }
                flags[0] = false;
                {
                    bit[1] saved = flags;
                    flags[0] = true;
                    if (saved == "0") { r += 1; }
                }
                flags[0] = false;
            }
            default { r = 9; }
        }
        x = int(flags[0]);''', ['3', '1'])

    prefix = '''OPENQASM 3.0; bit[3] flags = "001";
        int x = 0; int r = 0; int last = 4;'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            bit[3] saved = flags;
            flags <<= 1;
            r = r * 10 + int(uint[3](saved));
            saved = "111";
            x = x * 10 + int(uint[3](flags));
        }}''', ['124', '240'])


def check_static_selection_copy_initializers(bra):
    check_output(bra, '''OPENQASM 3.0; bit[4] flags = "1000";
        int x = 0; int r = 0;
        {
            bit[3] flags = flags[3:-1:1];
            r = int(uint[3](flags));
            {
                bit[3] saved = flags[{-1, 0, -3}];
                flags[0] = false;
                r = r * 10 + int(uint[3](saved));
            }
            bit[1] single = flags[0:0];
            if (single == "0") { r = r * 10 + 1; }
        }
        x = int(uint[4](flags));''', ['161', '8'])

    prefix = '''OPENQASM 3.0; bit[4] flags = "0001";
        int x = 0; int r = 0; int last = 4;'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            bit[3] reversed = flags[2:-1:0];
            bit[3] reordered = flags[{{-2, 0, 0}}];
            flags <<= 1;
            r = r * 10 + int(uint[3](reversed));
            x = x * 10 + int(uint[3](reordered));
            reversed = "111";
            reordered = "000";
        }}
        x = x * 10 + int(uint[4](flags));''', ['421', '6018'])


def check_runtime_index_set_initializers(bra):
    prefix = '''OPENQASM 3.0; bit[4] flags = "1001";
        int x = 0; int r = 0; int last = 4;'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            bit[3] saved = flags[{{i - 1, i - 1, -1}}];
            bit[1] single = flags[{{i - 1}}];
            flags <<= 1;
            r = r * 10 + int(uint[3](saved));
            if (single == "1") {{ x += 1; }}
            saved = "000";
            single[0] = false;
        }}
        x = x * 10 + int(uint[4](flags));''', ['733', '38'])

    for index, selector in ((3, '{0, index}'), (0, '{index, 3}')):
        source = f'''OPENQASM 3.0; bit[3] flags = "101"; int index = {index}; int r = 7; int x = 1;
            if (REACHED) {{ bit[2] saved = flags[{selector}]; r = int(uint[2](saved)); }}'''
        check_output(bra, source.replace('REACHED', 'false'), ['7', '1'])
        result = run(bra, source.replace('REACHED', 'true'))
        if result.returncode == 0 or 'assertion_error' not in result.stderr or result.stdout:
            raise RuntimeError(f'Reached index-set initializer did not report an invalid index: {result}')


def check_runtime_range_initializers(bra):
    prefix = '''OPENQASM 3.0; bit[4] flags = "1001";
        int x = 0; int r = 0; int last = 4; int stride = -1;'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            bit[2] saved = flags[i - 1:stride:i - 2];
            bit[1] single = flags[i - 1:i - 1];
            flags <<= 1;
            r = r * 10 + int(uint[2](saved));
            if (single == "1") {{ x += 1; }}
            saved = "00";
            single[0] = false;
        }}
        x = x * 10 + int(uint[4](flags));''', ['311', '38'])

    for stride, last, description in ((1, 3, 'out-of-bounds range'), (1, 0, 'too-short range'),
                                      (1, 2, 'too-long range'), (0, 1, 'zero step')):
        source = f'''OPENQASM 3.0; bit[3] flags = "101";
            int stride = {stride}; int last = {last}; int r = 7; int x = 1;
            if (REACHED) {{ bit[2] saved = flags[0:stride:last]; r = int(uint[2](saved)); }}'''
        check_output(bra, source.replace('REACHED', 'false'), ['7', '1'])
        result = run(bra, source.replace('REACHED', 'true'))
        if result.returncode == 0 or 'assertion_error' not in result.stderr or result.stdout:
            raise RuntimeError(f'Reached range initializer did not reject a {description}: {result}')


def check_register_measurement_initializers(bra):
    check_output(bra, '''OPENQASM 3.1; include "stdgates.inc"; qubit[1] q;
        int selector = 1; int r = 0; int x = 0;
        x q[0];
        switch (selector) {
            case 1 { bit[1] q = measure q; if (q == "1") { r = 1; } }
            default { r = 9; }
        }
        bit[1] restored = measure q;
        x = int(restored[0]);''', ['1', '1'])

    prefix = '''OPENQASM 3.0; include "stdgates.inc"; qubit[3] q;
        int r = 0; int x = 1; int last = 4;'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            reset q;
            if (i == 1) {{ x q[2]; }} else if (i == 2) {{ x q[0]; x q[1]; }}
            bit[3] saved = measure q;
            r = r * 10 + int(uint[3](saved));
            saved = "111";
        }}''', ['430', '1'])

    prefix = 'qubit[2] q; h q[0]; s q[0]; cx q[0], q[1]; bool reached = false; int last = 1; '
    amplitude = 1 / math.sqrt(2)
    for body in (
            'if (reached) { { bit[2] saved = measure q; } }',
            'for int i in [0:1] { continue; bit[2] saved = measure q; }',
            'for int i in [0:last] { break; bit[2] saved = measure q; }',
            'while (true) { break; bit[2] saved = measure q; }',
            'for int i in [1:0] { bit[2] saved = measure q; }'):
        check_amplitudes(bra, prefix + body, [amplitude, 0j, 0j, 1j * amplitude])


def check_static_qubit_selection_measurement_initializers(bra):
    check_output(bra, '''OPENQASM 3.0; include "stdgates.inc"; qubit[4] q;
        const int TOP = 3; int last = 1; int r = 0; int x = 0;
        for int i in [0:last] {
            reset q;
            if (i == 0) { x q[3]; x q[0]; } else { x q[1]; }
            bit[2] descending = measure q[TOP:-2:1];
            bit[3] reordered = measure q[{1, -1, 0}];
            bit[1] single = measure q[TOP:TOP];
            r = r * 100 + int(uint[2](descending)) * 10 + int(uint[3](reordered));
            if (single == "1") { x += 1; }
        }''', ['1621', '1'])

    prefix = 'qubit[2] q; h q[0]; s q[0]; cx q[0], q[1]; bool reached = false; int last = 1; '
    amplitude = 1 / math.sqrt(2)
    for body in (
            'if (reached) { bit[2] saved = measure q[{1, 0}]; }',
            'for int i in [0:1] { continue; bit[2] saved = measure q[1:-1:0]; }',
            'for int i in [0:last] { break; bit[1] saved = measure q[{0}]; }',
            'while (true) { break; bit[1] saved = measure q[1:1]; }',
            'for int i in [1:0] { bit[2] saved = measure q[{1, 0}]; }'):
        check_amplitudes(bra, prefix + body, [amplitude, 0j, 0j, 1j * amplitude])


def check_constant_bit_register_copy_initializers(bra):
    prefix = '''OPENQASM 3.0; const bit[3] MASK = "110"; const bit[1] ONE = "1";
        int r = 0; int x = 0; int last = 4;'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            bit[3] MASK = MASK;
            bit[1] ONE = ONE;
            if (ONE == "1") {{ x += 1; }}
            r = r * 100 + int(uint[3](MASK)) * 10;
            MASK = "001";
            ONE[0] = false;
            r += int(uint[3](MASK));
        }}
        x = x * 100 + int(uint[3](MASK)) * 10 + int(uint[1](ONE));''', ['616161', '361'])


def check_static_constant_bit_selection_initializers(bra):
    prefix = '''OPENQASM 3.0; const bit[4] MASK = "1000"; const int TOP = 3;
        int r = 0; int x = 0; int last = 4;'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            bit[3] reordered = MASK[{{-1, 0, TOP}}];
            bit[1] single = MASK[TOP:TOP];
            bit[3] MASK = MASK[TOP:-1:1];
            r = r * 100 + int(uint[3](MASK)) * 10 + int(uint[3](reordered));
            if (single == "1") {{ x += 1; }}
            MASK = "111";
            reordered = "000";
            single[0] = false;
        }}
        x = x * 10 + int(uint[4](MASK));''', ['151515', '38'])


def check_runtime_constant_bit_set_initializers(bra):
    word_width = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    bits = '1' + '0' * (word_width - 1) + '1'
    prefix = f'''OPENQASM 3.0; const bit[{word_width + 1}] MASK = "{bits}";
        int r = 0; int x = 0; int last = 4;'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            int index = {word_width} + i - 3;
            bit[1] single = MASK[{{index}}];
            bit[3] MASK = MASK[{{index, index, -1}}];
            r = r * 10 + int(uint[3](MASK));
            if (single == "1") {{ x += 1; }}
            MASK = "000";
            single[0] = false;
        }}
        x = x * 100 + int(MASK[0]) * 10 + int(MASK[-1]);''', ['447', '111'])

    for index, selector in ((3, '{0, index}'), (0, '{index, 3}')):
        source = f'''OPENQASM 3.0; const bit[3] MASK = "101"; int index = {index}; int r = 7; int x = 1;
            if (REACHED) {{ bit[2] saved = MASK[{selector}]; r = int(uint[2](saved)); }}'''
        check_output(bra, source.replace('REACHED', 'false'), ['7', '1'])
        result = run(bra, source.replace('REACHED', 'true'))
        if result.returncode == 0 or 'assertion_error' not in result.stderr or result.stdout:
            raise RuntimeError(f'Reached constant index-set initializer did not report an invalid index: {result}')


def check_runtime_constant_bit_range_initializers(bra):
    word_width = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    bits = '101' + '0' * (word_width - 3) + '1'
    prefix = f'''OPENQASM 3.0; const bit[{word_width + 1}] MASK = "{bits}";
        int r = 0; int x = 0; int last = 4; int stride = -1;'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            int first = -i;
            bit[1] single = MASK[first:first];
            bit[2] MASK = MASK[first:stride:first - 1];
            r = r * 10 + int(uint[2](MASK));
            if (single == "1") {{ x += 1; }}
            MASK = "00";
            single[0] = false;
        }}
        x = x * 100 + int(MASK[0]) * 10 + int(MASK[-1]);''', ['121', '211'])

    for stride, last, description in ((1, 3, 'out-of-bounds range'), (1, 0, 'too-short range'),
                                      (1, 2, 'too-long range'), (0, 1, 'zero step')):
        source = f'''OPENQASM 3.0; const bit[3] MASK = "101";
            int stride = {stride}; int last = {last}; int r = 7; int x = 1;
            if (REACHED) {{ bit[2] saved = MASK[0:stride:last]; r = int(uint[2](saved)); }}'''
        check_output(bra, source.replace('REACHED', 'false'), ['7', '1'])
        result = run(bra, source.replace('REACHED', 'true'))
        if result.returncode == 0 or 'assertion_error' not in result.stderr or result.stdout:
            raise RuntimeError(f'Reached constant range initializer did not reject a {description}: {result}')


def check_runtime_range_complement_initializers(bra):
    prefix = '''OPENQASM 3.0; bit[4] flags = "1000"; const bit[4] MASK = "0101";
        int r = 0; int x = 0; int last = 4; int stride = -1;'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            bit[2] saved = ~flags[i - 1:stride:i - 2];
            bit[1] single = ~MASK[i - 1:i - 1];
            flags <<= 1;
            r = r * 10 + int(uint[2](saved));
            if (single == "1") {{ x += 1; }}
            saved = "11";
            single[0] = false;
        }}
        x = x * 100 + int(uint[4](flags)) * 10 + int(uint[4](MASK));''', ['133', '105'])

    for register, stride, last, description in (
            ('flags', 1, 3, 'out-of-bounds range'), ('MASK', 1, 0, 'too-short range'),
            ('flags', 1, 2, 'too-long range'), ('MASK', 0, 1, 'zero step')):
        source = f'''OPENQASM 3.0; const bit[3] MASK = "101"; bit[3] flags = "101";
            int stride = {stride}; int last = {last}; int r = 7; int x = 1;
            if (REACHED) {{ bit[2] saved = ~{register}[0:stride:last]; r = int(uint[2](saved)); }}'''
        check_output(bra, source.replace('REACHED', 'false'), ['7', '1'])
        result = run(bra, source.replace('REACHED', 'true'))
        if result.returncode == 0 or 'assertion_error' not in result.stderr or result.stdout:
            raise RuntimeError(f'Reached range complement initializer did not reject a {description}: {result}')


def check_runtime_range_bitwise_initializers(bra):
    prefix = '''OPENQASM 3.0; bit[4] flags = "1001"; const bit[4] MASK = "1001";
        bit[2] fixed = "01"; const bit[2] KEY = "10";
        int r = 0; int x = 0; int last = 4; int stride = -1;'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            bit[2] anded = flags[i - 1:stride:i - 2] & "10";
            bit[2] ored = fixed | flags[i - 1:stride:i - 2];
            bit[2] xored = KEY ^ MASK[i - 1:stride:i - 2];
            bit[1] single = flags[i - 1:i - 1] ^ "1";
            flags <<= 1;
            r = r * 1000 + int(uint[2](anded)) * 100 + int(uint[2](ored)) * 10 + int(uint[2](xored));
            if (single == "0") {{ x += 1; }}
            anded = "11";
            ored = "00";
            xored = "11";
            single[0] = true;
        }}
        x = x * 100 + int(uint[4](flags)) * 10 + int(uint[4](MASK));''', ['231010012', '389'])

    for last, description in ((0, 'too-short range'), (2, 'too-long range'), (3, 'out-of-bounds range')):
        source = f'''OPENQASM 3.0; const bit[3] MASK = "101";
            int last = {last}; int r = 7; int x = 1;
            if (REACHED) {{ bit[2] saved = MASK[0:last] ^ "10"; r = int(uint[2](saved)); }}'''
        check_output(bra, source.replace('REACHED', 'false'), ['7', '1'])
        result = run(bra, source.replace('REACHED', 'true'))
        if result.returncode == 0 or 'assertion_error' not in result.stderr or result.stdout:
            raise RuntimeError(f'Reached bitwise initializer did not reject a {description}: {result}')


def check_local_boolean_and_bit_constants(bra):
    for selector, expected in ((1, '13'), (2, '21')):
        check_output(bra, f'''OPENQASM 3.1; const bool FLAG=true;
            int x=4; int r=0; int selector={selector};
            if (selector==1) {{ const bool FLAG=!FLAG; const bit B=!FLAG;
                if (B) {{ r+=10; }} {{ const bit B=0; if (!B) {{ r+=2; }} }} }}
            else {{ const bit B=1; const bool FLAG=B; if (FLAG) {{ r+=20; }} }}
            switch(selector) {{ case 1 {{ const bit B=1; r+=int(B); }}
                default {{ const bool B=true; r+=int(B); }} }}''', [expected, '4'])

    prefix = 'OPENQASM 3.0; const bool FLAG=true; int r=0; int x=4; int last=4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i=-1; while (i<last)', 'i+=1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            const bool FLAG=!FLAG; const bit B=!FLAG;
            if (i==0) {{ continue; }}
            if (i==4) {{ break; }}
            if (B) {{ r=r*10+i; }}
        }}''', ['123', '4'])


def check_local_constant_bit_registers(bra):
    check_output(bra, '''OPENQASM 3.1; const bit[4] A="1010"; int r=0; int x=4; int selector=1;
        if (selector==1) { const bit[4] A=~A; r=int(uint[4](A)); }
        switch(selector) { case 1 { const bit[2] B=A[1:2]; r+=int(uint[2](B)); }
                           default { const bit[1] B="1"; r+=int(uint[1](B)); } }
        { const bit[4] A=rotl(A,1); r+=int(uint[4](A)); } r+=int(uint[4](A));''', ['21', '4'])

    prefix = 'OPENQASM 3.0; const bit[4] A="1010"; int r=0; int x=4; int last=4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i=-1; while (i<last)', 'i+=1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            const bit[4] A=~A; if (i==0) {{ continue; }}
            if (i==4) {{ break; }} r+=int(uint[4](A));
        }}''', ['15', '4'])


def check_local_angle_constants(bra):
    check_output(bra, '''OPENQASM 3.1; const int WIDTH=4; const angle[4] A=pi/2;
        int r=0; int x=4; int selector=1;
        if (selector==1) { const angle[WIDTH] A=A+angle[4](pi/2); r=int(uint[4](bit[4](A))); }
        switch(selector) { case 1 { const angle[4] A=pi/2; r+=int(uint[4](bit[4](A))); }
                           default { const angle[4] A=pi; r+=int(uint[4](bit[4](A))); } }
        { const angle[8] A=A; r+=int(uint[8](bit[8](A)))/16; }
        r+=int(uint[4](bit[4](A)));''', ['20', '4'])

    prefix = 'OPENQASM 3.0; const angle[4] A=pi/2; int r=0; int x=4; int last=4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i=-1; while (i<last)', 'i+=1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            const angle[4] A=A+angle[4](pi/2); if (i==0) {{ continue; }}
            if (i==4) {{ break; }} r+=int(uint[4](bit[4](A)));
        }}''', ['24', '4'])

    amplitude = 1 / math.sqrt(2)
    check_amplitudes(bra, 'qubit q; h q; { const angle[4] A=pi; p(A) q; }',
                     [amplitude, -amplitude])


def check_local_complex_constants(bra):
    check_output(bra, '''OPENQASM 3.1; const complex C=1+2im; int r=0; int x=4; int selector=1;
        if (selector==1) { const complex C=C+1; r=int(real(C)); }
        switch(selector) { case 1 { const complex[float] C=1+3im; r+=int(imag(C)); }
                           default { const complex C=2; r+=int(real(C)); } }
        { const complex C=C+1im; r+=int(imag(C)); } r+=int(real(C));''', ['9', '4'])

    prefix = 'OPENQASM 3.0; const complex C=1+1im; int r=0; int x=4; int last=4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i=-1; while (i<last)', 'i+=1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            const complex C=C+1im; if (i==0) {{ continue; }}
            if (i==4) {{ break; }} r+=int(imag(C));
        }}''', ['6', '4'])

    amplitude = 1 / math.sqrt(2)
    check_amplitudes(bra, 'qubit q; h q; { const complex C=0+pi*1im; p(imag(C)) q; }',
                     [amplitude, -amplitude])


def check_local_float_constants(bra):
    check_output(bra, '''OPENQASM 3.1; const float C=1.0; int r=0; int x=4; int selector=1;
        if (selector==1) { const float C=C+1; r=int(C); }
        switch(selector) { case 1 { const float C=cos(0); r+=int(C); }
                           default { const float C=2.0; r+=int(C); } }
        { const float C=C+2; r+=int(C); } r+=int(C);''', ['7', '4'])

    prefix = 'OPENQASM 3.0; const float C=1.0; int r=0; int x=4; int last=4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i=-1; while (i<last)', 'i+=1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            const float C=C+1; if (i==0) {{ continue; }}
            if (i==4) {{ break; }} r+=int(C);
        }}''', ['6', '4'])

    amplitude = 1 / math.sqrt(2)
    check_amplitudes(bra, 'qubit q; h q; { const float THETA=pi; p(THETA) q; }',
                     [amplitude, -amplitude])


def check_local_unsigned_constants(bra):
    prefix = 'OPENQASM 3.0; const uint WIDTH=4; int r=0; int x=int(WIDTH); int last=4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i=-1; while (i<last)', 'i+=1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i==0) {{ continue; }}
            if (i==4) {{ break; }}
            const uint[WIDTH] WIDTH=17;
            const uint[4] VALUE=WIDTH+1;
            bit[VALUE] bits="10";
            r+=int(VALUE)+int(~VALUE)+int(uint[2](bits));
        }}''', ['51', '4'])


def check_local_integer_constants(bra):
    check_output(bra, '''OPENQASM 3.0; const int A=2; const uint B=3;
        const float C=2.5; const complex D=1.0+2.0im;
        int r=A+int(B)+int(C)+int(real(D))+int(imag(D)); int x=A;
        { const int A=A+1; r+=A; }''', ['13', '2'])
    prefix = 'OPENQASM 3.0; const int N=4; int r=0; int x=N; int last=4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i=-1; while (i<last)', 'i+=1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i==0) {{ continue; }}
            if (i==4) {{ break; }}
            const int N=2; bit[N] b="10";
            r+=N+int(uint[2](b));
        }}''', ['12', '4'])


def check_uninitialized_bit_register_locals(bra):
    prefix = 'OPENQASM 3.0; bit[3] outer="101"; int r=0; int x=0; int last=4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i=-1; while (i<last)', 'i+=1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i==0) {{ continue; }}
            if (i==4) {{ break; }}
            bit[3] outer; bit[1] single;
            outer="101"; outer[0]=(i==2);
            single[0]=true;
            r=r*10+int(uint[3](outer));
            x+=int(uint[1](single));
            outer="000"; single="0";
        }} x=x*10+int(uint[3](outer));''', ['454', '35'])

    check_output(bra, '''OPENQASM 3.1; bit[2] outer="01"; int r=0; int x=0; int which=1;
        if (true) { bit[2] outer; outer="10"; r=int(uint[2](outer)); }
        switch (which) { case 1 { bit[1] saved; saved="1"; r+=int(uint[1](saved)); }
                         default { r=99; } }
        { bit[2] saved; saved[0]=true; saved[1]=true; r+=int(uint[2](saved)); }
        x=int(uint[2](outer));''', ['6', '1'])


def check_uninitialized_scalar_locals(bra):
    prefix = 'OPENQASM 3.0; int r=0; int x=99; int last=4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i=-1; while (i<last)', 'i+=1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i==0) {{ continue; }}
            if (i==4) {{ break; }}
            int v; uint[4] u; float f; complex c; angle[4] a; bool flag; bit b;
            v=i; u=uint(i); f=float(i)+0.5; c=f+1.0im; a=pi; flag=true; b=1;
            r+=v+int(u)+int(real(c))+int(imag(c))+int(uint[4](bit[4](a)))+int(flag)+int(b);
            v=99; u=15; f=99.0; c=99.0; a=0.0; flag=false; b=0;
        }}''', ['51', '99'])

    check_output(bra, '''OPENQASM 3.1; int r=0; int x=4; int selector=1;
        if (true) { int x; x=7; r=x; }
        switch (selector) { case 1 { float x; x=2.0; r+=int(x); }
                            default { r=99; } }
        { complex x; x=3.0im; r+=int(imag(x)); }''', ['12', '4'])


def check_angle_locals(bra):
    check_output(bra, '''OPENQASM 3.0; angle[4] original=3*pi/8; int r=0; int x=0;
        { angle[8] wide=original; angle[4] narrow=wide;
          r=int(uint[4](bit[4](narrow))); }
        x=int(uint[4](bit[4](original)));''', ['3', '3'])
    amplitude = 1 / math.sqrt(2)
    check_amplitudes(bra, 'qubit q; h q; { angle[4] theta=pi; p(theta) q; }',
                     [amplitude, -amplitude])
    prefix = 'OPENQASM 3.0; angle[4] outer=pi/2; int r=0; int x=0; int last=4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i=-1; while (i<last)', 'i+=1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i==0) {{ continue; }}
            if (i==4) {{ break; }}
            angle[4] outer=outer+angle[4](float(i)*pi/8);
            r=r*10+int(uint[4](bit[4](outer)));
            outer=0.0;
        }} x=int(uint[4](bit[4](outer)));''', ['567', '4'])

    for bound in (0, 1):
        source = f'''OPENQASM 3.0; int r=7; int x=1; int zero=0; int last={bound};
            for int i in [1:last] {{ angle[4] value=float(1/zero); r=0; }}'''
        if bound == 0:
            check_output(bra, source, ['7', '1'])
        else:
            result = run(bra, source)
            if result.returncode == 0 or 'integer division by zero' not in result.stderr or result.stdout:
                raise RuntimeError(f'Reached local angle initializer did not report division by zero: {result}')


def check_complex_locals(bra):
    prefix = 'OPENQASM 3.0; complex outer=1.0+2.0im; int r=0; int x=0; int last=4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i=-1; while (i<last)', 'i+=1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i==0) {{ continue; }}
            if (i==4) {{ break; }}
            complex outer=outer+float(i);
            r=r*10+int(real(outer));
            x+=int(imag(outer));
            outer=99.0;
        }} x=x*10+int(imag(outer));''', ['234', '62'])

    for bound in (0, 1):
        source = f'''OPENQASM 3.0; int r=7; int x=1; int zero=0; int last={bound};
            for int i in [1:last] {{ complex value=1/zero; r=int(real(value)); }}'''
        if bound == 0:
            check_output(bra, source, ['7', '1'])
        else:
            result = run(bra, source)
            if result.returncode == 0 or 'integer division by zero' not in result.stderr or result.stdout:
                raise RuntimeError(f'Reached local complex initializer did not report division by zero: {result}')


def check_float_locals(bra):
    prefix = 'OPENQASM 3.0; float outer=1.5; int r=0; int x=0; int last=4; '
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i=-1; while (i<last)', 'i+=1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i==0) {{ continue; }}
            if (i==4) {{ break; }}
            float outer=outer+float(i);
            r=r*10+int(outer);
            outer=99.0;
        }} x=int(outer);''', ['234', '1'])

    for bound in (0, 1):
        source = f'''OPENQASM 3.0; int r=7; int x=1; int zero=0; int last={bound};
            for int i in [1:last] {{ float value=float(1/zero); r=int(value); }}'''
        if bound == 0:
            check_output(bra, source, ['7', '1'])
        else:
            result = run(bra, source)
            if result.returncode == 0 or 'integer division by zero' not in result.stderr or result.stdout:
                raise RuntimeError(f'Reached local float initializer did not report division by zero: {result}')


def check_unsigned_locals(bra):
    prefix = '''OPENQASM 3.0; const int WIDTH = 4; uint[4] outer = 15;
        int r = 0; int x = 0; int last = 4;'''
    for header, update in (('for int i in [0:4]', ''), ('for int i in [0:last]', ''),
                           ('int i = -1; while (i < last)', 'i += 1;')):
        check_output(bra, prefix + f'''{header} {{
            {update}
            if (i == 0) {{ continue; }}
            if (i == 4) {{ break; }}
            uint[WIDTH] outer = outer + i;
            r = r * 10 + int(outer);
            outer = 14;
        }}
        x = int(outer);''', ['12', '15'])

    source = '''OPENQASM 3.0; float source_value = -1.0; int r = 7; int x = 1;
        if (REACHED) { uint[4] value = uint[4](source_value); r = int(value); }'''
    check_output(bra, source.replace('REACHED', 'false'), ['7', '1'])
    result = run(bra, source.replace('REACHED', 'true'))
    if result.returncode == 0 or 'REAL to UINT conversion out of range' not in result.stderr or result.stdout:
        raise RuntimeError(f'Reached local UINT conversion did not report its range error: {result}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', type=pathlib.Path, required=True)
    bra = parser.parse_args().bra.resolve()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for outer, expected in ((1, '102'), (2, '56'), (3, '10')):
        source = f'''OPENQASM 3.0; int x = {outer}; int r = 0;
            if (x == 1) {{
                int x = x + 10;
                if (x == 11) {{
                    int x = x + 80;
                    r = x;
                }}
                r += x;
            }} else if (x == 2) {{
                int x = x + 50;
                x += 4;
                r = x;
            }} else {{
                int x;
                x = 7;
                r = x + 3;
            }}'''
        check_output(bra, source, [expected, str(outer)])

    for failing_arm, then_value, else_value in ((1, '1 / zero', '42'), (2, '31', '1 / zero')):
        for selected_arm in (1, 2):
            source = f'''OPENQASM 3.0; int x = {selected_arm}; int r = 0; int zero = 0;
                if (x == 1) {{ int x = {then_value}; r = x; }}
                else {{ int x = {else_value}; r = x; }}'''
            if failing_arm == selected_arm:
                result = run(bra, source)
                if (result.returncode == 0 or 'integer division by zero' not in result.stderr
                        or result.stdout):
                    raise RuntimeError(f'Reached initializer did not report integer division by zero: {result}')
            else:
                check_output(bra, source, [then_value if selected_arm == 1 else else_value, str(selected_arm)])

    check_anonymous_blocks(bra)
    check_boolean_locals(bra)
    check_local_boolean_and_bit_constants(bra)
    check_local_constant_bit_registers(bra)
    check_local_angle_constants(bra)
    check_local_complex_constants(bra)
    check_local_float_constants(bra)
    check_local_unsigned_constants(bra)
    check_local_integer_constants(bra)
    check_uninitialized_bit_register_locals(bra)
    check_uninitialized_scalar_locals(bra)
    check_angle_locals(bra)
    check_complex_locals(bra)
    check_float_locals(bra)
    check_unsigned_locals(bra)
    check_bit_locals(bra)
    check_measurement_locals(bra)
    check_bit_register_locals(bra)
    check_bit_register_copy_initializers(bra)
    check_static_selection_copy_initializers(bra)
    check_runtime_index_set_initializers(bra)
    check_runtime_range_initializers(bra)
    check_register_measurement_initializers(bra)
    check_static_qubit_selection_measurement_initializers(bra)
    check_constant_bit_register_copy_initializers(bra)
    check_static_constant_bit_selection_initializers(bra)
    check_runtime_constant_bit_set_initializers(bra)
    check_runtime_constant_bit_range_initializers(bra)
    check_runtime_range_complement_initializers(bra)
    check_runtime_range_bitwise_initializers(bra)
    print('Block-local declaration and measurement checks passed')


if __name__ == '__main__':
    main()
