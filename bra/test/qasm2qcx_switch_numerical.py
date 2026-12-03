#!/usr/bin/env python3
"""Execute OpenQASM 3.1 switch dispatch, local declarations, and loop transfers with bra."""

import argparse
import importlib.util
import pathlib
import resource
import subprocess


path = pathlib.Path(__file__).parents[1] / 'qcx' / 'qasm2qcx.py'
spec = importlib.util.spec_from_file_location('qasm2qcx', path)
qasm2qcx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qasm2qcx)


def check_switch(bra, source, description, *, expected=None, diagnostic=None):
    lines = qasm2qcx.convert(source)
    result = subprocess.run([str(bra)], input='\n'.join(lines + ['PRINTLN R1']) + '\n',
                            text=True, capture_output=True, timeout=30)
    if diagnostic is not None:
        if result.returncode == 0 or diagnostic not in result.stderr:
            raise RuntimeError(f'{description} did not report {diagnostic!r}: {result}')
    elif result.returncode or result.stdout.splitlines() != [expected]:
        raise RuntimeError(f'{description} failed: {result}')


def check_local_declarations(bra):
    for selector, expected in ((1, '173001'), (2, '176002'), (3, '43003'), (4, '50004')):
        source = f'''OPENQASM 3.1; const int FIRST = 1; int x = {selector}; int r = 0;
            switch (x) {{
                case FIRST, 2 {{
                    int x = x + 10;
                    if (x > 0) {{
                        int x = x + 20;
                        switch (x) {{ case 31, 32 {{ int x = x + 100; r = x; }} }}
                        r += x;
                    }}
                    r += x;
                }}
                case 3 {{ int x = x + 40; r = x; }}
                default {{ int x = 50; r = x; }}
            }}
            r = 1000 * r + x;'''
        check_switch(bra, source, f'Local scopes with selector {selector}', expected=expected)

    for failing_arm, case_value, default_value in (
            (1, '1 / zero', '42'), (2, '31', '1 / zero')):
        for selector in (1, 2):
            source = f'''OPENQASM 3.1; int x = {selector}; int r = 0; int zero = 0;
                switch (x) {{
                    case 1 {{ int x = {case_value}; r = x; }}
                    default {{ int x = {default_value}; r = x; }}
                }}'''
            if selector == failing_arm:
                check_switch(bra, source, f'Reached local initializer in arm {failing_arm}',
                             diagnostic='integer division by zero')
            else:
                expected = case_value if selector == 1 else default_value
                check_switch(bra, source, f'Skipped local initializer in arm {failing_arm}', expected=expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', type=pathlib.Path, required=True)
    bra = parser.parse_args().bra.resolve()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    for value, expected in ((0, '11'), (1, '11'), (2, '22'), (3, '33')):
        source = f'''OPENQASM 3.1; int x = {value}; int r = 0;
            switch(x + 1) {{
              case 1, 2 {{ x = 100; r = 11; }}
              case 3 {{ r = 22; }}
              default {{ r = 33; }}
            }}'''
        check_switch(bra, source, f'Switch dispatch for {value}', expected=expected)
    source = 'OPENQASM 3.1; int x = 2; int r = 7; switch(x) { case 1 { r = 9; } }'
    check_switch(bra, source, 'Switch without matching case', expected='7')

    for stop in ('5', 'limit'):
        source = f'''OPENQASM 3.1; int r = 0; int limit = 5; int zero = 0;
            for int i in [0:{stop}] {{
                switch(i) {{
                    case 0 {{ r += 1; }}
                    case 1 {{ switch(r) {{ case 11 {{ continue; }} }} }}
                    case 3 {{ break; }}
                    case 5 {{ r = 1 / zero; }}
                    default {{ r += 2; }}
                }}
                r += 10;
            }}'''
        check_switch(bra, source, f'Switch loop transfers with stop {stop}', expected='23')

    source = '''OPENQASM 3.1; int r = 0; int i = 0;
        while (i < 5) {
            i += 1;
            switch(i) {
                case 1 { continue; }
                case 3 { break; }
                default { r += 2; }
            }
            r += 10;
        }'''
    check_switch(bra, source, 'Switch loop transfers within while', expected='12')

    native_min = qasm2qcx.QASM2QCXConverter.QCX_INT_MIN
    native_max = qasm2qcx.QASM2QCXConverter.QCX_INT_MAX
    for value, expected in ((native_min, '1'), (native_max, '2')):
        source = f'''OPENQASM 3.1; int r = 0; int x = {value};
            switch(x) {{ case {native_min} {{ r = 1; }} case {native_max} {{ r = 2; }} }}'''
        check_switch(bra, source, f'Switch dispatch at native INT boundary {value}', expected=expected)

    source = '''OPENQASM 3.1; int r = 0; int zero = 0; int x = X;
        switch(x) { case 1 { r = 7; } case 2 { r = 1 / zero; }
                    default { r = 1 / zero; } }'''
    check_switch(bra, source.replace('X', '1'), 'Unselected case and default', expected='7')
    for selector, branch in (('2', 'case'), ('3', 'default')):
        check_switch(bra, source.replace('X', selector), f'Selected {branch}',
                     diagnostic='integer division by zero')

    source = '''OPENQASM 3.1; int r = 7; int index = 1; array[int, 1] values = {0};
        if (REACH) { switch(values[index]) { case 0 { r = 9; } } }'''
    check_switch(bra, source.replace('REACH', 'false'), 'Skipped invalid selector', expected='7')
    check_switch(bra, source.replace('REACH', 'true'), 'Reached invalid selector',
                 diagnostic='assertion failed')
    check_local_declarations(bra)
    print('Switch dispatch, local scope, loop transfer, and runtime error checks passed')


if __name__ == '__main__':
    main()
