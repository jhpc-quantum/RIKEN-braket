#!/usr/bin/env python3
"""Report current integer-expression conversion and optional bra execution.

Run: python3 bra/test/qasm2qcx_integer_promotion_characterization.py --bra bra/bin/bra
This is a characterization tool, not a proposed semantics or conformance test.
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
    width = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    maximum = qasm2qcx.QASM2QCXConverter.QCX_INT_MAX
    minimum = qasm2qcx.QASM2QCXConverter.QCX_INT_MIN
    cases = (
        ('signed narrow addition', 'int[8]', '127', 'int[8]', '1', 'int[16]', 'A + B'),
        ('signed/unsigned narrow addition', 'int[8]', '-1', 'uint[8]', '1', 'int', 'A + B'),
        ('native signed + narrow unsigned', 'int', '-1', 'uint[8]', '1', 'int', 'A + B'),
        ('native signed + native unsigned', 'int', '-1', f'uint[{width}]', '1', 'uint', 'A + B'),
        ('two narrow unsigned additions', 'uint[8]', '255', 'uint[8]', '1', 'uint', 'A + B'),
        ('narrow unsigned nested division', 'uint[8]', '255', 'uint[8]', '1', 'uint', '(A + B) / uint[8](2)'),
        ('narrow unsigned comparison', 'uint[8]', '255', 'uint[8]', '1', 'bool', 'A > B'),
        ('narrow signed comparison', 'int[8]', '-1', 'int[8]', '1', 'bool', 'A < B'),
        ('native mixed comparison', 'int', '-1', f'uint[{width}]', '1', 'bool', 'A < B'),
        ('narrow unsigned shift', 'uint[8]', '128', 'uint[8]', '1', 'uint', 'A << B'),
        ('narrow signed shift', 'int[8]', '1', 'int', '1', 'int', 'A << B'),
        ('narrow unsigned power', 'uint[8]', '16', 'uint[8]', '2', 'uint', 'A ** B'),
        ('narrow signed power', 'int[8]', '2', 'int', '2', 'int', 'A ** B'),
        ('native signed addition overflow', 'int', str(maximum), 'int', '1', 'int', 'A + B'),
        ('native signed division overflow', 'int', str(minimum), 'int', '-1', 'int', 'A / B'),
    )
    print(f'Native QCX integer width: {width}; bra execution: {bra or "not requested"}')
    for label, at, av, bt, bv, rt, expr in cases:
        for constant in (True, False):
            qualifier = 'const ' if constant else ''
            source = (f'OPENQASM 3.0; {qualifier}{at} A = {av}; '
                      f'{qualifier}{bt} B = {bv}; {rt} r = {expr};')
            try:
                lines = qasm2qcx.convert(source)
            except qasm2qcx.QASM2QCXError as error:
                print(f'{label} | {"constant" if constant else "runtime"} | '
                      f'converter {type(error).__name__}: {error}')
                continue
            if bra is None:
                print(f'{label} | {"constant" if constant else "runtime"} | converter accepted')
                continue
            result = subprocess.run([str(bra)], input='\n'.join(lines + ['PRINTLN R1']) + '\n',
                                    text=True, capture_output=True, timeout=30)
            if result.returncode == 0:
                outcome = 'output ' + repr(result.stdout.strip())
            else:
                lines = [line for line in result.stderr.splitlines() if line.strip()]
                if ('MPI_INIT failed' in result.stderr or 'opal_ifinit: socket() failed' in result.stderr):
                    raise RuntimeError('bra could not start Open MPI; no execution results are valid')
                relevant = next((line.strip() for line in lines
                                 if 'overflow' in line.lower() or 'bad lexical cast' in line.lower()),
                                lines[0].strip() if lines else 'no diagnostic')
                outcome = f'bra exit {result.returncode}: {relevant}'
            print(f'{label} | {"constant" if constant else "runtime"} | {outcome}')

    for constant in (True, False):
        qualifier = 'const ' if constant else ''
        source = (f'OPENQASM 3.0; {qualifier}int[8] A = 127; '
                  'int[8] r = A; r += 1;')
        try:
            qasm2qcx.convert(source)
            outcome = 'converter accepted'
        except qasm2qcx.QASM2QCXError as error:
            outcome = f'converter {type(error).__name__}: {error}'
        print(f'narrow signed compound addition | {"constant" if constant else "runtime"} | {outcome}')

    extra = (
        ('signed array expression to sized scalar',
         'array[int[8], 2] a = {127, 1}; int[16] r = a[0] + a[1];'),
        ('narrow unsigned compound addition',
         'uint[8] r = 255; r += uint[8](1);'),
        ('narrow unsigned subtraction to signed',
         'uint[8] a = 0; uint[8] b = 1; int r = a - b;'),
        ('narrow unsigned nested comparison',
         'uint[8] a = 255; uint[8] b = 1; bool r = (a + b) == uint[8](0);'),
        ('skipped native overflow',
         f'int A = {maximum}; int r = 7; if (false) {{ r = A + 1; }}'),
    )
    for label, body in extra:
        try:
            lines = qasm2qcx.convert('OPENQASM 3.0; ' + body)
        except qasm2qcx.QASM2QCXError as error:
            print(f'{label} | converter {type(error).__name__}: {error}')
            continue
        if bra is None:
            print(f'{label} | converter accepted')
            continue
        result = subprocess.run([str(bra)], input='\n'.join(lines + ['PRINTLN R1']) + '\n',
                                text=True, capture_output=True, timeout=30)
        if result.returncode:
            raise RuntimeError(f'{label} did not execute successfully: {result.stderr}')
        print(f'{label} | output {result.stdout.strip()!r}')


if __name__ == '__main__':
    main()
