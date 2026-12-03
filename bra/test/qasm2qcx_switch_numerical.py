#!/usr/bin/env python3
"""Execute OpenQASM 3.1 switch dispatch and loop transfers with bra."""

import argparse
import importlib.util
import pathlib
import subprocess


path = pathlib.Path(__file__).parents[1] / 'qcx' / 'qasm2qcx.py'
spec = importlib.util.spec_from_file_location('qasm2qcx', path)
qasm2qcx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qasm2qcx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', type=pathlib.Path, required=True)
    bra = parser.parse_args().bra.resolve()
    for value, expected in ((0, '11'), (1, '11'), (2, '22'), (3, '33')):
        source = f'''OPENQASM 3.1; int x = {value}; int r = 0;
            switch(x + 1) {{
              case 1, 2 {{ x = 100; r = 11; }}
              case 3 {{ r = 22; }}
              default {{ r = 33; }}
            }}'''
        lines = qasm2qcx.convert(source)
        result = subprocess.run([str(bra)], input='\n'.join(lines + ['PRINTLN R1']) + '\n',
                                text=True, capture_output=True, timeout=30)
        if result.returncode or result.stdout.splitlines() != [expected]:
            raise RuntimeError(f'Switch dispatch for {value} failed: {result}')
    source = 'OPENQASM 3.1; int x = 2; int r = 7; switch(x) { case 1 { r = 9; } }'
    lines = qasm2qcx.convert(source)
    result = subprocess.run([str(bra)], input='\n'.join(lines + ['PRINTLN R1']) + '\n',
                            text=True, capture_output=True, timeout=30)
    if result.returncode or result.stdout.splitlines() != ['7']:
        raise RuntimeError(f'Switch without matching case failed: {result}')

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
        lines = qasm2qcx.convert(source)
        result = subprocess.run([str(bra)], input='\n'.join(lines + ['PRINTLN R1']) + '\n',
                                text=True, capture_output=True, timeout=30)
        if result.returncode or result.stdout.splitlines() != ['23']:
            raise RuntimeError(f'Switch loop transfers with stop {stop} failed: {result}')
    print('Switch dispatch and loop transfer checks passed')


if __name__ == '__main__':
    main()
