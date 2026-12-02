#!/usr/bin/env python3
"""Execute native INT boundary and skipped-path checks with bra.

Run: python3 bra/test/qasm2qcx_constant_int_boundaries_numerical.py --bra bra/bin/bra
"""

import argparse
import pathlib
import resource
import subprocess

from qasm2qcx_runtime_for_numerical import qasm2qcx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra.resolve()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    maximum = qasm2qcx.QASM2QCXConverter.QCX_INT_MAX
    minimum = qasm2qcx.QASM2QCXConverter.QCX_INT_MIN

    def run(source):
        lines = qasm2qcx.convert('OPENQASM 3.0; ' + source)
        return subprocess.run([str(bra)], input='\n'.join(lines + ['PRINTLN R1']) + '\n',
                              text=True, capture_output=True, timeout=30)

    expressions = (f'{maximum}+1', f'{minimum}-1', f'{maximum}*2',
                   f'{minimum}/-1', f'({maximum}+1)-1')
    for expression in expressions:
        reached = run(f'int r=7; r={expression};')
        if reached.returncode == 0 or 'overflow' not in reached.stderr.lower():
            raise RuntimeError(f'Expected checked overflow for {expression}: {reached}')
        skipped = run(f'int r=7; if(false) {{ r={expression}; }}')
        if skipped.returncode or skipped.stdout.splitlines() != ['7']:
            raise RuntimeError(f'Skipped overflow was evaluated for {expression}: {skipped}')
        short = run(f'bool r=false && (({expression}) == 0);')
        if short.returncode or short.stdout.splitlines() != ['0']:
            raise RuntimeError(f'Short-circuited overflow was evaluated for {expression}: {short}')

    for expression, expected in ((f'{maximum}-1', maximum - 1),
                                 (f'{minimum}+1', minimum + 1),
                                 (f'{minimum}%-1', 0)):
        result = run(f'int r={expression};')
        if result.returncode or result.stdout.splitlines() != [str(expected)]:
            raise RuntimeError(f'Valid boundary result for {expression}: {result}')

    result = run(f'int r=7; for int i in [1:0] {{ r={maximum}+1; }}')
    if result.returncode or result.stdout.splitlines() != ['7']:
        raise RuntimeError(f'Empty loop evaluated overflow: {result}')
    result = run('int r=7; r=1/0;')
    if result.returncode == 0 or 'division by zero' not in result.stderr.lower():
        raise RuntimeError(f'Expected reached division by zero: {result}')
    result = run('int r=7; if(false) { r=1/0; }')
    if result.returncode or result.stdout.splitlines() != ['7']:
        raise RuntimeError(f'Skipped division by zero was evaluated: {result}')
    print('Native INT constant arithmetic boundary checks passed')


if __name__ == '__main__':
    main()
