#!/usr/bin/env python3
"""Check runtime range copies to bit-alias index-set destinations."""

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
    for source in ('bit[4] src="1000";', 'const bit[4] src="1000";'):
        for i, j in ((0, 1), (2, 0), (-1, -3)):
            for first, step, last in ((2, 1, 3), (-1, -1, -2), (-4, 2, -2)):
                expected = ['0'] * 4
                for alias_index, source_index in zip((i, j), range(first, last + (1 if step > 0 else -1), step)):
                    expected[(3, 0, 1)[alias_index % 3]] = '1000'[-1 - (source_index % 4)]
                check_program(bra, source + ''' bit[4] bits="0000"; let a=bits[{{3,0,1}}];
                    int i={}; int j={}; int first={}; int step={}; int last={};
                    a[{{i,j}}]=src[first:step:last];'''.format(i, j, first, step, last),
                    tuple('BITS15:{}'.format(n) for n in range(4)), expected)
        for i, j, first, last in ((0, 2, 0, 1), (0, 3, 0, 1), (0, 1, 0, 2), (0, 1, 4, 5)):
            check_program(bra, source + ''' bit[4] bits; let a=bits[{{3,0,3}}];
                int i={}; int j={}; int first={}; int last={}; a[{{i,j}}]=src[first:last];'''.format(
                    i, j, first, last), (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int i=0; int j=1;
        int first=2; int last=3; a[{i,j}]=bits[first:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}]; let b=a[{2,0}];
        bit[4] src="1000"; int i=0; int j=1; int first=3; int last=2;
        b[{i,j}]=src[first:-1:last];''', ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['0', '1', '0', '0'])
    check_program(bra, '''bit[4] bits="0000"; bit[2] other="11"; let a=bits[{3,0}];
        bit[4] src="1000"; int i=0; int last=3; {let bits=other[0:1]; a[{i,1}]=src[2:last];}''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3', 'OTHER31:0', 'OTHER31:1'),
        ['1', '0', '0', '0', '1', '1'])
    check_program(bra, '''bit[4] bits="0000"; bit[4] src="1010"; int limit=1;
        for int i in [0:limit] {let a=bits[{3,0}]; a[{0+i}]=src[i:i];}''',
        ('BITS15:0', 'BITS15:3'), ['1', '0'])
    check_program(bra, '''bit[4] bits="1111"; let a=bits[1:2]; bit[4] src="1000"; int zero=0;
        if(false) {a[{1/zero,0}]=src[1/zero:0:3];}''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '1', '1', '1'])
    print('Runtime range to alias index-set destination checks passed')


if __name__ == '__main__':
    main()
