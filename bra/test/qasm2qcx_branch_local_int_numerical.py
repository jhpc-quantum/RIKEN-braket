#!/usr/bin/env python3
"""Execute OpenQASM if/else-local integer declarations with bra."""

import argparse
import importlib.util
import pathlib
import resource
import subprocess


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

    print('Branch-local integer scope and initializer checks passed')


if __name__ == '__main__':
    main()
