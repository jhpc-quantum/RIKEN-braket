#!/usr/bin/env python3
"""Characterize constant and runtime native INT boundaries for #691.

Run: python3 bra/test/qasm2qcx_constant_int_boundaries_characterization.py --bra bra/bin/bra
This reports observed behavior; it is not a conformance test.
"""

import argparse
import importlib.util
import pathlib
import resource
import subprocess


path = pathlib.Path(__file__).parents[1] / 'qcx' / 'qasm2qcx.py'
spec = importlib.util.spec_from_file_location('qasm2qcx', path)
qasm2qcx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qasm2qcx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', type=pathlib.Path)
    args = parser.parse_args()
    bra = args.bra.resolve() if args.bra else None
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    maximum = qasm2qcx.QASM2QCXConverter.QCX_INT_MAX
    minimum = qasm2qcx.QASM2QCXConverter.QCX_INT_MIN
    cases = (
        ('constant addition overflow', f'const int A={maximum}; int r=A+1;'),
        ('constant subtraction overflow', f'const int A={minimum}; int r=A-1;'),
        ('constant multiplication overflow', f'const int A={maximum}; int r=A*2;'),
        ('constant division overflow', f'const int A={minimum}; int r=A / -1;'),
        ('constant declaration overflow', f'const int A={maximum}; const int R=A+1; int r=R;'),
        ('nested intermediate overflow', f'const int A={maximum}; int r=(A+1)-1;'),
        ('valid maximum boundary', f'const int A={maximum}; int r=A-1;'),
        ('valid minimum boundary', f'const int A={minimum}; int r=A+1;'),
        ('constant zero divisor', 'const int A=1; const int Z=0; const int R=A/Z; int r=R;'),
        ('runtime zero divisor', 'int r=1/0;'),
        ('runtime addition overflow', f'int A={maximum}; int r=A+1;'),
        ('runtime subtraction overflow', f'int A={minimum}; int r=A-1;'),
        ('runtime multiplication overflow', f'int A={maximum}; int r=A*2;'),
        ('runtime division overflow', f'int A={minimum}; int r=A / -1;'),
        ('skipped literal addition', f'int r=0; if(false) {{ r={maximum}+1; }}'),
        ('skipped named-constant addition', f'const int A={maximum}; int r=0; if(false) {{ r=A+1; }}'),
        ('short-circuit addition', f'const int A={maximum}; bool r=false && ((A+1)>0);'),
        ('empty-loop addition', f'const int A={maximum}; int r=0; for int i in [1:0] {{ r=A+1; }}'),
    )
    print(f'Native INT range: [{minimum}, {maximum}]; bra: {bra or "not requested"}')
    for label, source in cases:
        try:
            lines = qasm2qcx.convert('OPENQASM 3.0; ' + source)
        except qasm2qcx.QASM2QCXError as error:
            print(f'{label} | converter {type(error).__name__}: {error}')
            continue
        if bra is None:
            print(f'{label} | converter accepted')
            continue
        result = subprocess.run([str(bra)], input='\n'.join(lines + ['PRINTLN R1']) + '\n',
                                text=True, capture_output=True, timeout=30)
        if 'MPI_INIT failed' in result.stderr or 'opal_ifinit: socket() failed' in result.stderr:
            raise RuntimeError('bra could not start Open MPI; execution results are not valid')
        if result.returncode == 0:
            outcome = f'output {result.stdout.strip()!r}'
        else:
            messages = [line.strip() for line in result.stderr.splitlines() if line.strip()]
            relevant = next((line for line in messages if 'overflow' in line.lower()
                             or 'bad lexical cast' in line.lower() or 'division by zero' in line.lower()),
                            messages[0] if messages else 'no diagnostic')
            outcome = f'bra exit {result.returncode}: {relevant}'
        print(f'{label} | {outcome}')


if __name__ == '__main__':
    main()
