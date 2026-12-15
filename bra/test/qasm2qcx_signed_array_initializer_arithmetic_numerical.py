#!/usr/bin/env python3
"""Execute signed-array initializer arithmetic through bra (#816)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def normalize(value, width):
    bits = value % (1 << width)
    return bits - (1 << width) if bits >= (1 << (width - 1)) else bits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''array[int[8],2] a={127,-128}; int i=-1;
        array[int[8],3] b={a[0]+1,-a[i],int[8](a[i])+a[0]};
        array[int[8],2] c={127,c[0]+1};''',
        ('B1:0', 'B1:1', 'B1:2', 'C1:0', 'C1:1'),
        ['-128', '-128', '-1', '127', '-128'])
    check_program(bra, 'array[int[8],1] a={1}; int i=2; array[int[8],1] b={a[i]+1};',
                  (), [], diagnostic='assertion failed in ASSERT')
    native = qasm2qcx.QASM2QCXConverter.QCX_INT_MAX.bit_length() + 1
    for source_width in (1, 8, native):
        for target_width in (1, 8, native):
            value = normalize(-1, source_width)
            source = (f'array[int[{source_width}],2] a={{-1,1}}; int i=-2; '
                      f'array[int[{target_width}],2] b={{a[i]+1,-int[{source_width}](a[i])}};')
            check_program(bra, source, ('B1:0', 'B1:1'),
                          [str(normalize(value + 1, target_width)), str(normalize(-value, target_width))])
    prefix = 'array[int[8],1] a={1}; int i=2; int z=0; '
    for values, diagnostic in (('a[i]+1, 1/z', 'assertion failed in ASSERT'),
                               ('1/z, a[i]+1', 'integer division by zero')):
        check_program(bra, prefix + f'array[int[8],2] b={{{values}}};', (), [], diagnostic=diagnostic)
    maximum = qasm2qcx.QASM2QCXConverter.QCX_INT_MAX
    width = native
    check_program(bra, f'array[int[{width}],1] a={{{maximum}}}; '
                  f'array[int[8],1] b={{a[0]+1}};', (), [], diagnostic='integer arithmetic overflow')
    check_program(bra, 'array[int[8],1] a={1}; int i=-2; array[int[8],1] b={a[i]+1};',
                  (), [], diagnostic='assertion failed in ASSERT')
    print('Signed array initializer arithmetic numerical checks passed')


if __name__ == '__main__':
    main()
