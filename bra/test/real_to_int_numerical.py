#!/usr/bin/env python3
"""Characterize safe, in-range QCX REAL/COMPLEX-to-INT conversions.

Run: python3 bra/test/real_to_int_numerical.py --bra bra/bin/bra
"""

import argparse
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
    print('In-range, skipped, and out-of-range REAL-to-INT checks passed')


if __name__ == '__main__':
    main()
