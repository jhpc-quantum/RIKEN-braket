#!/usr/bin/env python3
"""Check fixed-width assignments to runtime ranges through bit aliases."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    bits = tuple('BITS15:{}'.format(i) for i in range(4))
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}]; bit[2] src="10";
        int first=0; int last=1; a[first:last]=src;''', bits, ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}];
        int first=0; int last=1; a[first:last]=bits[2:3];''', bits, ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,3}];
        int first=0; int last=2; a[first:2:last]="10";''', (), [],
        diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}];
        int first=0; int last=2; a[first:last]="10";''', (), [],
        diagnostic='assertion failed in ASSERT')
    print('Runtime alias-range destination checks passed')


if __name__ == '__main__':
    main()
