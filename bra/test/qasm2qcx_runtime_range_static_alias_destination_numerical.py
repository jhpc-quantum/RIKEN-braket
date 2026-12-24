#!/usr/bin/env python3
"""Check runtime range copies to static bit-alias destinations."""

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
        check_program(bra, source + ''' bit[4] bits="0000"; let a=bits[{3,0,1}];
            int first=2; int last=3; bits[{3,0}]=src[first:last];''',
            ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
        check_program(bra, source + ''' bit[4] bits="0000"; let a=bits[{3,0,1}];
            a[0:1]=src[2:3];''',
            ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
        check_program(bra, source + ''' bit[4] bits; int first=0; int last=2;
            bits[{3,0}]=src[first:last];''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; int first=2; int last=3;
        bits[{3,0}]=bits[first:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1111"; bit[4] src="1000"; int zero=0;
        if(false) {bits[0:1]=src[1/zero:0:3];}''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '1', '1', '1'])
    for source in ('bit[4] src="1000";', 'const bit[4] src="1000";'):
        for target, mapped in (('a[0:1]', (3, 0)), ('a[{2,0}]', (1, 3)), ('a[2:-1:1]', (1, 0))):
            for first, step, last in ((2, 1, 3), (-1, -1, -2), (-4, 2, -2)):
                positions = range(first, last + (1 if step > 0 else -1), step)
                expected = ['0'] * 4
                for dest, pos in zip(mapped, positions):
                    expected[dest] = '1000'[-1 - (pos % 4)]
                check_program(bra, source + ''' bit[4] bits="0000"; let a=bits[{{3,0,1}}];
                    int first={}; int step={}; int last={}; {}=src[first:step:last];'''.format(
                        first, step, last, target), tuple('BITS15:{}'.format(i) for i in range(4)), expected)
        for first, last in ((0, 2), (4, 5)):
            check_program(bra, source + ''' bit[4] bits; let a=bits[1:2]; int first={}; int last={};
                a[0:1]=src[first:last];'''.format(first, last), (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int first=2; int last=3;
        a[0:1]=bits[first:last];''', ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}]; let b=a[{2,0}];
        bit[4] src="1000"; int first=3; int last=2; b[0:1]=src[first:-1:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['0', '1', '0', '0'])
    check_program(bra, '''bit[4] bits="0000"; bit[2] other="11"; let a=bits[{3,0}];
        bit[4] src="1000"; int last=3; {let bits=other[0:1]; a[0:1]=src[2:last];}''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3', 'OTHER31:0', 'OTHER31:1'),
        ['1', '0', '0', '0', '1', '1'])
    check_program(bra, '''bit[4] bits="0000"; bit[4] src="1010"; int limit=1;
        for int i in [0:limit] {let a=bits[{3,0}]; a[0:0]=src[i:i];}''',
        ('BITS15:0', 'BITS15:3'), ['0', '1'])
    check_program(bra, '''bit[4] bits="1111"; let a=bits[1:2]; bit[4] src="1000"; int zero=0;
        if(false) {a[0:1]=src[1/zero:0:3];}''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '1', '1', '1'])
    print('Runtime range to static alias destination checks passed')


if __name__ == '__main__':
    main()
