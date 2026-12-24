#!/usr/bin/env python3
"""Check runtime index-set bitwise assignments from runtime alias ranges."""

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
        for operator, expected in (('&=', ['1', '0', '1', '1']),
                                   ('|=', ['1', '1', '1', '1']),
                                   ('^=', ['1', '1', '0', '1'])):
            check_program(bra, source + ''' bit[4] result="1111"; int i=1; int j=2;
                int first=2; int last=3; result[{i,j}] ''' + operator + ' bits[first:last];',
                ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), expected)
            for i, j, first, last in ((0, -4, 2, 3), (0, 4, 2, 3), (0, 1, 0, 2)):
                check_program(bra, source + ''' bit[4] result="1111"; int i={}; int j={};
                    int first={}; int last={}; result[{{i,j}}] {} bits[first:last];'''.format(
                        i, j, first, last, operator), (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; int i=0; int j=1; int first=3; int last=2;
        bits[{i,j}] ^= bits[first:-1:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="1000"; bit[4] result="1111"; int zero=0;
        if(false) {result[{1/zero,0}] ^= bits[1/zero:0:3];}''',
        ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '1', '1', '1'])
    for source in ('bit[4] bits="1000";', 'const bit[4] bits="1000";'):
        for operator, function in (('&=', lambda x, y: x & y), ('|=', lambda x, y: x | y),
                                   ('^=', lambda x, y: x ^ y)):
            for i, j in ((0, 1), (3, 1), (-1, -2)):
                for first, step, last in ((0, 1, 1), (-1, -1, -2), (-3, 2, -1)):
                    positions = range(first, last + (1 if step > 0 else -1), step)
                    selected = [int('1000'[-1 - (3, 0, 3)[pos % 3]]) for pos in positions]
                    expected = [0, 1, 0, 1]
                    for index, value in zip((i, j), selected):
                        expected[index % 4] = function(expected[index % 4], value)
                    check_program(bra, source + ''' let a=bits[{{3,0,3}}]; bit[4] result="1010";
                        int i={}; int j={}; int first={}; int step={}; int last={};
                        result[{{i,j}}] {} a[first:step:last];'''.format(i, j, first, step, last, operator),
                        tuple('RESULT63:{}'.format(n) for n in range(4)), list(map(str, expected)))
            for i, j, first, last in ((0, -4, 0, 1), (0, 4, 0, 1), (0, 1, 0, 2), (0, 1, 3, 4)):
                check_program(bra, source + ''' let a=bits[{{3,0,3}}]; bit[4] result;
                    int i={}; int j={}; int first={}; int last={}; result[{{i,j}}] {} a[first:last];'''.format(
                        i, j, first, last, operator), (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int i=0; int j=3;
        int first=0; int last=1; bits[{i,j}] ^= a[first:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '1'])
    check_program(bra, '''const bit[4] bits="1000"; bit[2] other="00"; let a=bits[{3,0}];
        bit[4] result="0000"; int i=1; int last=1;
        {let bits=other[0:1]; result[{i,2}] |= a[0:last];}''',
        ('RESULT63:1', 'RESULT63:2', 'OTHER31:0', 'OTHER31:1'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1010"; bit[4] result="0000"; int limit=1;
        for int i in [0:limit] {let a=bits[{3,1}]; result[{i}] ^= a[i:i];}''',
        ('RESULT63:0', 'RESULT63:1'), ['1', '1'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[1:2]; bit[4] result="1111"; int zero=0;
        if(false) {result[{1/zero,0}] ^= a[1/zero:0:3];}''',
        ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '1', '1', '1'])
    print('Runtime alias-range index-set bitwise checks passed')


if __name__ == '__main__':
    main()
