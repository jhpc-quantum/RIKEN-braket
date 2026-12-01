#!/usr/bin/env python3
"""Execute same-width UINT/INT round trips through qasm2qcx and bra.

Run: python3 bra/test/qasm2qcx_signed_uint_cast_numerical.py --bra bra/bin/bra
"""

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
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra.resolve()
    native = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    widths = tuple(dict.fromkeys((1, 2, 3, 4, 8, native)))
    cases = []
    for width in widths:
        sign, modulus = 1 << (width - 1), 1 << width
        patterns = range(modulus) if width <= 8 else sorted({0, 1, sign - 1, sign, sign + 1, modulus - 1})
        cases.extend((width, pattern) for pattern in patterns)
    source = ['OPENQASM 3.0;', f'array[int, {len(cases)}] observed;',
              f'array[uint, {len(cases)}] restored;']
    for width in widths:
        source.extend((f'uint[{width}] u{width} = 0;', f'int[{width}] s{width} = 0;',
                       f'uint[{width}] v{width} = 0;'))
    expected = []
    for index, (width, pattern) in enumerate(cases):
        sign, modulus = 1 << (width - 1), 1 << width
        signed = pattern if pattern < sign else pattern - modulus
        source.extend((f'u{width} = {pattern};', f's{width} = int[{width}](u{width});',
                       f'v{width} = uint[{width}](s{width});',
                       f's{width} = int[{width}](v{width});',
                       f'u{width} = uint[{width}](int[{width}](u{width}));',
                       f'observed[{index}] = s{width};', f'restored[{index}] = u{width};'))
        expected.extend((str(signed), str(pattern)))
    lines = qasm2qcx.convert('\n'.join(source))
    for index in range(len(cases)):
        lines.extend((f'PRINTLN OBSERVED255:{index}', f'PRINTLN RESTORED255:{index}'))
    result = subprocess.run([str(bra)], input='\n'.join(lines) + '\n', text=True,
                            capture_output=True, timeout=90)
    actual = result.stdout.splitlines()
    if result.returncode or actual != expected:
        mismatch = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                        min(len(actual), len(expected)))
        raise RuntimeError(f'Signed/unsigned cast failed at output {mismatch}: '
                           f'actual={actual[mismatch:mismatch + 1]}, '
                           f'expected={expected[mismatch:mismatch + 1]}, '
                           f'exit={result.returncode}, stderr={result.stderr}')
    print(f'Checked {len(cases)} same-width signed/unsigned round trips')


if __name__ == '__main__':
    main()
