#!/usr/bin/env python3
"""Characterize safe, in-range QCX REAL/COMPLEX-to-INT conversions.

Run: python3 bra/test/real_to_int_numerical.py --bra bra/bin/bra
"""

import argparse
import math
import pathlib
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', type=pathlib.Path, required=True)
    bra = parser.parse_args().bra.resolve()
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
    print('In-range and skipped REAL-to-INT characterization passed')


if __name__ == '__main__':
    main()
