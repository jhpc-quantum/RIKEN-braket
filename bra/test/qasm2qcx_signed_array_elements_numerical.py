#!/usr/bin/env python3
"""Execute sized signed array initialization and element writes with bra."""

import argparse
import pathlib
import resource

from qasm2qcx_integer_array_numerical import check_error
from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    width = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    minimum = qasm2qcx.QASM2QCXConverter.QCX_INT_MIN
    maximum = qasm2qcx.QASM2QCXConverter.QCX_UINT_MAX
    source = f'''int source = 255; uint bits = {maximum}; int i = -1;
        array[int[8], 3] a = {{128, -129, source}};
        array[int[1], 1] b = {{1}};
        array[int[{width}], 2] c = {{bits, {minimum}}};
        a[i] = source; a[0] = -129; int bad = 3; int zero = 0;
        if (false) {{ a[bad] = 1 / zero; }}'''
    check_program(bra, source, ('A1:0', 'A1:1', 'A1:2', 'B1:0', 'C1:0', 'C1:1', 'I1', 'SOURCE63'),
                  ['127', '127', '-1', '-1', '-1', str(minimum), '-1', '255'])
    for index in (-4, 3):
        check_error(bra, f'array[int[8], 3] a = {{1, 2, 3}}; int i = {index}; a[i] = 255;',
                    'assertion failed in ASSERT')
    check_program(bra, '''array[int[8], 3] a = {128, -129, 255}; int i = -1;
        a[i] = a[i]; a[0] = a[1];
        array[int[8], 3] b = a;
        b[1:2] = b[0:1];
        int start = 0; int stop = 1; a[start:stop] = b[start:stop];''',
                  ('A1:0', 'A1:1', 'A1:2', 'B1:0', 'B1:1', 'B1:2', 'I1'),
                  ['127', '127', '-1', '127', '127', '127', '-1'])
    print('Sized signed array initializer and element checks passed')


if __name__ == '__main__':
    main()
