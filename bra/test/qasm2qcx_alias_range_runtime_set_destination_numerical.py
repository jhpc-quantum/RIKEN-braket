#!/usr/bin/env python3
"""Check runtime alias-range copies to runtime index-set destinations."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for source in ('bit[4] bits="1000";', 'const bit[4] bits="1000";'):
        check_program(bra, source + ''' bit[4] result="0000"; int i=3; int j=0;
            int first=2; int last=3; result[{i,j}]=bits[first:last];''',
            ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '0', '0', '0'])
        check_program(bra, source + ''' bit[4] result; int i=0; int j=-4;
            int first=2; int last=3; result[{i,j}]=bits[first:last];''',
            (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, source + ''' bit[4] result; int i=0; int j=4;
            int first=2; int last=3; result[{i,j}]=bits[first:last];''',
            (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, source + ''' bit[4] result; int i=0; int j=1;
            int first=0; int last=2; result[{i,j}]=bits[first:last];''',
            (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; int i=3; int j=0; int first=2; int last=3;
        bits[{i,j}]=bits[first:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1000"; bit[4] result="1111"; int zero=0;
        if(false) {result[{1/zero,0}]=bits[1/zero:0:3];}''',
        ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '1', '1', '1'])
    for source in ('bit[4] bits="1000";', 'const bit[4] bits="1000";'):
        check_program(bra, source + ''' let a=bits[{3,0,3}]; bit[4] result="0000";
            int i=3; int j=0; int first=0; int last=1; result[{i,j}]=a[first:last];''',
            ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['0', '0', '0', '1'])
        check_program(bra, source + ''' let a=bits[{3,0,3}]; bit[4] result="0000";
            int i=-1; int first=-1; int step=-1; int last=-2; result[{i,1}]=a[first:step:last];''',
            ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['0', '0', '0', '1'])
        for i, j, first, last in ((0, -4, 0, 1), (0, 4, 0, 1), (0, 1, 0, 2), (0, 1, 3, 4)):
            check_program(bra, source + ''' let a=bits[{{3,0,3}}]; bit[4] result;
                int i={}; int j={}; int first={}; int last={}; result[{{i,j}}]=a[first:last];'''.format(
                    i, j, first, last), (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int i=0; int j=3;
        int first=0; int last=1; bits[{i,j}]=a[first:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; bit[4] result="0000";
        bit[2] other="00"; int i=1; int last=1;
        {let bits=other[0:1]; result[{i,2}]=a[0:last];}''',
        ('RESULT63:1', 'RESULT63:2', 'OTHER31:0', 'OTHER31:1'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1010"; bit[4] result="0000"; int limit=1;
        for int i in [0:limit] {let a=bits[{3,1}]; result[{i}]=a[i:i];}''',
        ('RESULT63:0', 'RESULT63:1'), ['1', '1'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[1:2]; bit[4] result="1111"; int zero=0;
        if(false) {result[{1/zero,0}]=a[1/zero:0:3];}''',
        ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '1', '1', '1'])
    print('Runtime alias-range index-set destination checks passed')


if __name__ == '__main__':
    main()
