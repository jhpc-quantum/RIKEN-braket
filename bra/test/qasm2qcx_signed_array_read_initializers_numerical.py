#!/usr/bin/env python3
"""Execute sized signed array read initializers with bra.

Run: python3 bra/test/qasm2qcx_signed_array_read_initializers_numerical.py --bra bra/bin/bra
"""

import argparse
import pathlib
import resource

from qasm2qcx_integer_array_numerical import check_error
from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def normalize(value, width):
    bits = value % (1 << width)
    return bits - (1 << width) if bits >= (1 << (width - 1)) else bits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    native = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    minimum = qasm2qcx.QASM2QCXConverter.QCX_INT_MIN
    for source_width in (1, 8, native):
        for destination_width in (1, 8, native):
            values = [normalize(value, source_width) for value in (128, -129, minimum)]
            source = f'''array[int[{source_width}], 3] a = {{128, -129, {minimum}}};
                int i = -1; int j = 0;
                array[int[{destination_width}], 3] b = {{a[i], int[{source_width}](a[j]), a[1]}};'''
            expected = [normalize(values[2], destination_width), normalize(values[0], destination_width),
                        normalize(values[1], destination_width), *values, -1, 0]
            check_program(bra, source, ('B1:0', 'B1:1', 'B1:2', 'A1:0', 'A1:1', 'A1:2', 'I1', 'J1'),
                          list(map(str, expected)))
    for index in (-4, 3):
        check_error(bra, f'array[int[8], 3] a = {{1, 2, 3}}; int i = {index}; '
                    'array[int[16], 1] b = {a[i]};', 'assertion failed in ASSERT')
    print('Sized signed array read initializer checks passed')


if __name__ == '__main__':
    main()
