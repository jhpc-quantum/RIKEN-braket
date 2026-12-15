#!/usr/bin/env python3
"""Execute bit-register-to-signed casts through the converter and bra."""

import argparse
import re
import subprocess

from test_qasm2qcx import convert, qasm2qcx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True)
    args = parser.parse_args()
    native = qasm2qcx.QASM2QCXConverter.QCX_INT_MAX.bit_length() + 1
    cases = []
    for width in dict.fromkeys((1, 2, 8, native)):
        sign = 1 << (width - 1)
        for pattern in sorted({0, sign - 1, sign, (1 << width) - 1}):
            cases.append((width, pattern))
    source = ['OPENQASM 3;', f'array[int, {len(cases)}] result;']
    expected = []
    for index, (width, pattern) in enumerate(cases):
        source.extend((f'bit[{width}] b{index}="{pattern:0{width}b}";',
                       f'result[{index}]=int[{width}](b{index});'))
        expected.append(str(pattern if pattern < 1 << (width - 1) else pattern - (1 << width)))
    lines = convert('\n'.join(source))
    match = next(re.match(r'LET (RESULT\d+):0 :=', line) for line in lines
                 if re.match(r'LET (RESULT\d+):0 :=', line))
    storage = match.group(1)
    lines.extend(f'PRINTLN {storage}:{index}' for index in range(len(cases)))
    result = subprocess.run([args.bra], input='\n'.join(lines) + '\n',
                            text=True, capture_output=True, timeout=90)
    if result.returncode or result.stdout.splitlines() != expected:
        raise RuntimeError(f'Unexpected output: {result.stdout!r}; stderr: {result.stderr!r}')
    print(f'Checked {len(cases)} signed bit-register casts')


if __name__ == '__main__':
    main()
