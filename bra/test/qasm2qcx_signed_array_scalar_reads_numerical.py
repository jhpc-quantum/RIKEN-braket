#!/usr/bin/env python3
"""Execute direct sized signed array reads in scalar assignments with bra."""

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
    source = f'''array[int[8], 2] a = {{128, -129}}; int i = -1;
        int[16] x = a[0]; int[1] y = a[i]; int[{width}] z = a[0];
        array[int[{width}], 1] b = {{{minimum}}}; int[8] n = b[0];
        int bad = 2; if (false) {{ x = a[bad]; }}'''
    check_program(bra, source, ('X1', 'Y1', 'Z1', 'N1', 'I1'),
                  ['-128', '-1', '-128', '0', '-1'])
    for index in (-3, 2):
        check_error(bra, f'array[int[8], 2] a = {{1, 2}}; int i = {index}; int[8] x = a[i];',
                    'assertion failed in ASSERT')
    source = '''array[int[8], 2] a = {128, -129}; int i = -1;
        int[16] x = int[16](a[0]); int[1] y = int[1](a[i]);
        int z = int[8](a[i]); uint[8] bits = uint[8](int[8](a[0]));
        int bad = 2; if (false) { x = int[8](a[bad]); }
        for int j in [1:0] { x = int[8](a[bad]); }'''
    check_program(bra, source, ('X1', 'Y1', 'Z1', 'BITS15', 'I1'),
                  ['-128', '-1', '127', '128', '-1'])
    for index in (-3, 2):
        check_error(bra, f'array[int[8], 2] a = {{1, 2}}; int i = {index}; int x = int[8](a[i]);',
                    'assertion failed in ASSERT')
    print('Sized signed array scalar reads passed')


if __name__ == '__main__':
    main()
