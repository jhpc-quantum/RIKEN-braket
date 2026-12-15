#!/usr/bin/env python3
"""Execute casts of signed-array arithmetic through bra (#818)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''array[int[8],2] a={127,-128}; int i=0; int j=-1;
        int r=int[8](a[i]+1)+1; int n=int[16](int[8](a[i]+1));
        array[int[8],2] b={int[8](a[i]+1),int[8](-a[j])};
        a[i]=int[8](a[i]+1);''',
        ('R1', 'N1', 'B1:0', 'B1:1', 'A1:0'), ['-127', '-128', '-128', '-128', '-128'])
    check_program(bra, 'array[int[8],1] a={1}; int i=2; int x=int[8](a[i]+1);',
                  (), [], diagnostic='assertion failed in ASSERT')
    print('Casts of signed-array arithmetic numerical checks passed')


if __name__ == '__main__':
    main()
