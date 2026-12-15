#!/usr/bin/env python3
"""Check explicit sized signed casts in arithmetic through bra (#814)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''bit[8] bits="11111111"; uint[8] u=255; float f=2.9;
        array[int[8],2] a={-128,3}; int i=0;
        int x=int[8](bits)+1; int y=-int[8](a[i]);
        int z=int[8](u)+int[8](f); int[8] narrow=int[8](127)+1;
        int[8] target=1; target+=int[8](a[i]);''',
        ('X1', 'Y1', 'Z1', 'NARROW63', 'TARGET63'), ['0', '128', '1', '-128', '-127'])
    minimum = qasm2qcx.QASM2QCXConverter.QCX_INT_MIN
    width = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    check_program(bra, f'int[{width}] x={minimum}; int r=-int[{width}](x);',
                  (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, 'array[int[8],1] a={1}; int i=2; int r=int[8](a[i])+1;',
                  (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, 'array[int[8],1] a={1}; int i=2; int r=7; '
                  'if(false) {r=int[8](a[i])+1;}', ('R1',), ['7'])
    print('Signed cast arithmetic numerical checks passed')


if __name__ == '__main__':
    main()
