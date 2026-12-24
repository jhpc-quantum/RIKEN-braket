#!/usr/bin/env python3
"""Check bitwise assignments from runtime alias ranges to runtime ranges."""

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
            check_program(bra, source + ''' bit[4] result="1111"; int lo=1; int hi=2;
                int first=2; int last=3; result[lo:hi] ''' + operator + ' bits[first:last];',
                ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), expected)
            for lo, hi, first, last in ((0, 1, 0, 2), (0, 4, 0, 1), (0, 1, 4, 5), (-4, 0, 0, 3)):
                check_program(bra, source + ''' bit[4] result="1111"; int lo={}; int hi={};
                    int first={}; int last={}; result[lo:hi] {} bits[first:last];'''.format(
                        lo, hi, first, last, operator), (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; int lo=0; int hi=1; int first=3; int last=2;
        bits[lo:hi] ^= bits[first:-1:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="1000"; bit[4] result="1111"; int zero=0;
        if(false) {result[1/zero:0:3] ^= bits[1/zero:0:3];}''',
        ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '1', '1', '1'])
    for source in ('bit[4] bits="1000";', 'const bit[4] bits="1000";'):
        for operator, function in (('&=', lambda x, y: x & y), ('|=', lambda x, y: x | y),
                                   ('^=', lambda x, y: x ^ y)):
            for lo, ds, hi, first, ss, last in ((0, 1, 2, 0, 1, 2),
                                                (3, -1, 1, -1, -1, -3),
                                                (0, 2, 2, 0, 2, 2),
                                                (-1, -1, -3, -3, 1, -1)):
                destinations = range(lo, hi + (1 if ds > 0 else -1), ds)
                positions = range(first, last + (1 if ss > 0 else -1), ss)
                expected = [0, 1, 0, 1]
                for dest, pos in zip(destinations, positions):
                    value = int('1000'[-1 - (3, 0, 3)[pos % 3]])
                    expected[dest % 4] = function(expected[dest % 4], value)
                check_program(bra, source + ''' let a=bits[{{3,0,3}}]; bit[4] result="1010";
                    int lo={}; int ds={}; int hi={}; int first={}; int ss={}; int last={};
                    result[lo:ds:hi] {} a[first:ss:last];'''.format(lo, ds, hi, first, ss, last, operator),
                    tuple('RESULT63:{}'.format(i) for i in range(4)), list(map(str, expected)))
            for lo, hi, first, last in ((0, 1, 0, 2), (0, 4, 0, 1), (0, 1, 3, 4), (-4, 0, 0, 4)):
                check_program(bra, source + ''' let a=bits[{{3,0,3}}]; bit[4] result="1111";
                    int lo={}; int hi={}; int first={}; int last={}; result[lo:hi] {} a[first:last];'''.format(
                        lo, hi, first, last, operator), (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int lo=0; int hi=1;
        int first=0; int last=1; bits[lo:hi] ^= a[first:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '1'])
    check_program(bra, '''const bit[4] bits="1000"; bit[2] other="00"; let a=bits[{3,0}];
        bit[4] result="0000"; int hi=1; {let bits=other[0:1]; result[0:hi] |= a[0:hi];}''',
        ('RESULT63:0', 'RESULT63:1', 'OTHER31:0', 'OTHER31:1'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1010"; bit[4] result="0000"; int limit=1;
        for int i in [0:limit] {let a=bits[{3,1}]; result[i:i] ^= a[i:i];}''',
        ('RESULT63:0', 'RESULT63:1'), ['1', '1'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[1:2]; bit[4] result="1111"; int zero=0;
        if(false) {result[1/zero:0:3] ^= a[1/zero:0:3];}''',
        ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '1', '1', '1'])
    print('Runtime alias range-to-range bitwise checks passed')


if __name__ == '__main__':
    main()
