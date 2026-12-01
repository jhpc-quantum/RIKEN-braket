#!/usr/bin/env python3
"""Characterize safe, in-range QCX REAL/COMPLEX-to-INT conversions.

Run: python3 bra/test/real_to_int_numerical.py --bra bra/bin/bra
"""

import argparse
import ctypes
import math
import pathlib
import resource
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', type=pathlib.Path, required=True)
    bra = parser.parse_args().bra.resolve()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    source = '''QUBITS 0
VAR R REAL 2
VAR Z COMPLEX
VAR N INT
VAR I INT
VAR E REAL
LET I := 1
LET R:1 := -3.9
LET Z := :COMPLEX:R:1
LET N := :INT:R:I
PRINTLN N
LET N := :INT:3.9
PRINTLN N
LET N := :INT::PI
PRINTLN N
LET N := :INT:Z
PRINTLN N
LET N := 10
LET N %= :INT:R:I
PRINTLN N
JUMP SKIP
LET N := :INT:1e100
@SKIP
PRINTLN N
APPLY E <- EXP :REAL::INT:R:I
PRINTLN E
'''
    result = subprocess.run([str(bra)], input=source, text=True,
                            capture_output=True, timeout=30)
    lines = result.stdout.splitlines()
    if (result.returncode or len(lines) != 7 or lines[:6] != ['-3', '3', '3', '-3', '1', '1']
            or not math.isclose(float(lines[6]), math.exp(-3), rel_tol=1e-5)):
        raise RuntimeError(f'REAL-to-INT characterization failed: '
                           f'exit={result.returncode}, stdout={result.stdout!r}, stderr={result.stderr!r}')
    for setup, operand in (('', ':INT:1e100'), ('LET R := 1e100\n', ':INT:R'),
                           ('LET Z := :COMPLEX:1e100\n', ':INT:Z')):
        failure = subprocess.run([str(bra)], input=('QUBITS 0\nVAR R REAL\nVAR Z COMPLEX\nVAR N INT\n'
                                 + setup + f'LET N := {operand}\n'), text=True,
                                 capture_output=True, timeout=30)
        if failure.returncode == 0 or 'REAL to INT conversion out of range' not in failure.stderr:
            raise RuntimeError(f'Missing REAL-to-INT diagnostic for {operand}: {failure.stderr!r}')

    # These exact-neighbor cases target the default double REAL build. The
    # standalone C++ test covers the configured float and long-double types.
    limit = 1 << (ctypes.sizeof(ctypes.c_int) * 8 - 1)
    candidates = (-float(limit), math.nextafter(-float(limit), -math.inf),
                  math.nextafter(-float(limit), math.inf),
                  math.nextafter(float(limit), -math.inf), 0.0, -0.0, 3.9, -3.9)
    valid = tuple(value for value in candidates if -limit <= math.trunc(value) < limit)
    program = ['QUBITS 0', 'VAR N INT']
    for value in valid:
        program.extend((f'LET N := :INT:{value!r}', 'PRINTLN N'))
    observed = subprocess.run([str(bra)], input='\n'.join(program) + '\n', text=True,
                              capture_output=True, timeout=30)
    expected = [str(math.trunc(value)) for value in valid]
    if observed.returncode or observed.stdout.splitlines() != expected:
        raise RuntimeError(f'Boundary conversion failed: {observed}')

    for instruction in ('LET N := :INT:R', 'LET N := :INT:Z',
                        'LET N := VALUES::INT:R', 'JUMPIF DONE N == :INT:R',
                        'LET N %= :INT:R', 'APPLY E <- EXP :REAL::INT:R'):
        setup = ('QUBITS 0\nVAR R REAL\nVAR Z COMPLEX\nVAR E REAL\nVAR N INT\n'
                 'VAR VALUES INT 2\nLET N := 7\nLET R := 1e100\nLET Z := :COMPLEX:R\n')
        invalid = subprocess.run([str(bra)], input=setup + instruction + '\n@DONE\n',
                                 text=True, capture_output=True, timeout=30)
        if invalid.returncode == 0 or 'REAL to INT conversion out of range' not in invalid.stderr:
            raise RuntimeError(f'Missing checked diagnostic for {instruction}: {invalid.stderr!r}')
        skipped = subprocess.run([str(bra)], input=setup + 'JUMP DONE\n' + instruction
                                 + '\n@DONE\nPRINTLN N\n', text=True, capture_output=True, timeout=30)
        if skipped.returncode or skipped.stdout.splitlines() != ['7']:
            raise RuntimeError(f'Skipped instruction evaluated {instruction}: {skipped}')
    for numerator in ('1.0', '-1.0', '0.0'):
        setup = ('QUBITS 0\nVAR R REAL\nVAR Z COMPLEX\nVAR ZERO REAL\nVAR N INT\n'
                 f'LET R := {numerator}\nLET R /= ZERO\nLET Z := :COMPLEX:R\n')
        for operand in (':INT:R', ':INT:Z'):
            invalid = subprocess.run([str(bra)], input=setup + f'LET N := {operand}\n',
                                     text=True, capture_output=True, timeout=30)
            if invalid.returncode == 0 or 'REAL to INT conversion out of range' not in invalid.stderr:
                raise RuntimeError(f'Nonfinite conversion accepted for {operand}: {invalid.stderr!r}')
    print('REAL-to-INT boundary, instruction-path, and skipped checks passed')


if __name__ == '__main__':
    main()
