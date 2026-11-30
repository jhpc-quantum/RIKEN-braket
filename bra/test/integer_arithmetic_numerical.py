#!/usr/bin/env python3
"""Characterize representable QCX INT arithmetic at native boundaries.

Run: python3 bra/test/integer_arithmetic_numerical.py --bra bra/bin/bra
"""

import argparse
import ctypes
import pathlib
import resource
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', type=pathlib.Path, required=True)
    bra = parser.parse_args().bra.resolve()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    width = ctypes.sizeof(ctypes.c_int) * 8
    minimum, maximum = -(1 << (width - 1)), (1 << (width - 1)) - 1
    values = (minimum, minimum + 1, -2, -1, 0, 1, 2, maximum - 1, maximum)
    operations = (('+=', lambda a, b: a + b),
                  ('-=', lambda a, b: a - b),
                  ('*=', lambda a, b: a * b))
    lines = ['QUBITS 0', 'VAR A INT', 'VAR B INT', 'VAR VALUES INT 2',
             'VAR INDEX INT', 'LET INDEX := 1', 'LET VALUES:0 := 17']
    expected = []
    for operator, compute in operations:
        for lhs in values:
            for rhs in values:
                result = compute(lhs, rhs)
                if not minimum <= result <= maximum:
                    continue
                for target, operand in (('A', str(rhs)), ('A', 'B'),
                                        ('VALUES:INDEX', 'B')):
                    lines.extend((f'LET {target} := {lhs}', f'LET B := {rhs}',
                                  f'LET {target} {operator} {operand}',
                                  f'PRINTLN {target} B VALUES:0 INDEX'))
                    expected.append(f'{result} {rhs} 17 1')

        for lhs in (-1, 0, 1):
            result = compute(lhs, lhs)
            lines.extend((f'LET A := {lhs}', f'LET A {operator} A', 'PRINTLN A'))
            expected.append(str(result))

    # An unreachable overflowing instruction must never be evaluated.
    lines.extend((f'LET A := {maximum}', 'JUMP DONE', 'LET A += 1',
                  '@DONE', 'PRINTLN A'))
    expected.append(str(maximum))
    result = subprocess.run([str(bra)], input='\n'.join(lines) + '\n', text=True,
                            capture_output=True, timeout=60)
    actual = result.stdout.splitlines()
    if result.returncode != 0 or actual != expected:
        mismatch = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                        min(len(actual), len(expected)))
        raise RuntimeError(f'INT arithmetic test failed at output {mismatch}: '
                           f'exit={result.returncode}, '
                           f'actual={actual[mismatch:mismatch + 1]}, '
                           f'expected={expected[mismatch:mismatch + 1]}, '
                           f'stderr={result.stderr}')
    for operator, lhs, rhs in (('+=', maximum, 1), ('+=', minimum, -1),
                               ('-=', minimum, 1), ('-=', maximum, -1),
                               ('*=', maximum, 2), ('*=', minimum, -1),
                               ('*=', -1, minimum), ('*=', minimum, 2)):
        for target, operand in (('A', str(rhs)), ('A', 'B'), ('VALUES:INDEX', 'B')):
            instruction = f'LET {target} {operator} {operand}'
            source = ('QUBITS 0\nVAR A INT\nVAR B INT\nVAR VALUES INT 2\n'
                      f'VAR INDEX INT\nLET INDEX := 1\nLET {target} := {lhs}\n'
                      f'LET B := {rhs}\n{instruction}\n')
            failure = subprocess.run([str(bra)], input=source, text=True,
                                     capture_output=True, timeout=30)
            if (failure.returncode == 0 or
                    f'integer arithmetic overflow in {instruction}' not in failure.stderr):
                raise RuntimeError(f'Missing overflow diagnostic for {instruction}: {failure.stderr}')
    print(f'Checked {len(expected)} representable and skipped-path cases')


if __name__ == '__main__':
    main()
