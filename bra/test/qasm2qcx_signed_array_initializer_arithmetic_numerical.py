#!/usr/bin/env python3
"""Execute signed-array initializer arithmetic through bra (#816)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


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
    print('Signed array initializer arithmetic numerical checks passed')


if __name__ == '__main__':
    main()
