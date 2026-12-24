#!/usr/bin/env python3
"""Check existing runtime alias-set writes and named range-copy destinations."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for source in ('bit[4] src="1000";', 'const bit[4] src="1000";'):
        check_program(bra, source + ''' bit[4] bits="0000"; int i=3; int j=0; int first=2; int last=3;
            bits[{i,j}]=src[first:last];''',
            ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
        check_program(bra, source + ''' bit[4] bits="0000"; let a=bits[{3,0,1}]; int i=0; int j=1;
            a[{i,j}]=src[2:3];''', ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
        check_program(bra, source + ''' bit[4] bits; int i=0; int j=1; int first=0; int last=2;
            bits[{i,j}]=src[first:last];''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,3}]; int i=0; int j=2;
        a[{i,j}]="10";''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; int i=3; int j=0; int first=2; int last=3;
        bits[{i,j}]=bits[first:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1111"; let a=bits[1:2]; int zero=0;
        if(false) {a[{1/zero,0}]="10";}''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '1', '1', '1'])
    print('Runtime alias-set destination baseline checks passed')


if __name__ == '__main__':
    main()
