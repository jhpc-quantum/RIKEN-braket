#!/usr/bin/env python3
"""Characterize runtime bit index-set assignment before alias support (#880)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    # Reverse the end bits of the source. Both RHS bits must be read before
    # either destination is written.
    check_program(bra, '''bit[4] bits="1000"; int i=0; int j=3;
        bits[{i,j}]=bits[{j,i}];''', ('BITS15:0', 'BITS15:3'), ['1', '0'])
    # Equal destinations after negative-index normalization fail before an
    # invalid RHS index can be evaluated.
    check_program(bra, '''bit[4] bits="1010"; int i=3; int j=-1; int bad=4;
        bits[{i,j}]=bits[{bad,0}];''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1010"; int zero=0;
        if(false) {bits[{1/zero,0}]=bits[{1/zero,0}];}''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['0', '1', '0', '1'])
    print('Runtime bit index-set assignment baseline checks passed')


if __name__ == '__main__':
    main()
