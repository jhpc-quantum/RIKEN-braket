#!/usr/bin/env python3
"""Check copies from runtime alias ranges to runtime register ranges."""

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
        check_program(bra, source + ''' bit[4] result="0000";
            int lo=1; int hi=2; int first=2; int last=3;
            result[lo:hi]=bits[first:last];''',
            ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['0', '0', '1', '0'])
        for lo, hi, first, last in ((0, 1, 0, 2), (0, 4, 0, 1), (0, 1, 4, 5)):
            check_program(bra, source + ''' bit[4] result; int lo={}; int hi={};
                int first={}; int last={}; result[lo:hi]=bits[first:last];'''.format(lo, hi, first, last),
                (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; int lo=0; int hi=3; int first=3; int last=0;
        bits[lo:hi]=bits[first:-1:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1000"; bit[4] result="1111"; int zero=0;
        if(false) {result[1/zero:0:3]=bits[1/zero:0:3];}''',
        ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '1', '1', '1'])
    for source in ('bit[4] bits="1000";', 'const bit[4] bits="1000";'):
        for lo, step, hi, first, source_step, last in ((0, 1, 2, 0, 1, 2),
                                                      (3, -1, 1, -1, -1, -3),
                                                      (0, 2, 2, 0, 2, 2),
                                                      (-1, -1, -3, -3, 1, -1)):
            indices = list(range(lo, hi + (1 if step > 0 else -1), step))
            source_indices = list(range(first, last + (1 if source_step > 0 else -1), source_step))
            expected = ['0'] * 4
            for dest, src in zip(indices, source_indices):
                expected[dest % 4] = '1000'[-1 - (3, 0, 3)[src % 3]]
            check_program(bra, source + ''' let a=bits[{{3,0,3}}]; bit[4] result="0000";
                int lo={}; int ds={}; int hi={}; int first={}; int ss={}; int last={};
                result[lo:ds:hi]=a[first:ss:last];'''.format(lo, step, hi, first, source_step, last),
                tuple('RESULT63:{}'.format(i) for i in range(4)), expected)
        for lo, hi, first, last in ((0, 1, 0, 2), (0, 4, 0, 1), (0, 1, 3, 4), (-4, 0, 0, 4)):
            check_program(bra, source + ''' let a=bits[{{3,0,3}}]; bit[4] result;
                int lo={}; int hi={}; int first={}; int last={}; result[lo:hi]=a[first:last];'''.format(
                    lo, hi, first, last), (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int lo=0; int hi=1;
        int first=0; int last=1; bits[lo:hi]=a[first:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '1'])
    check_program(bra, '''const bit[4] bits="1000"; bit[2] other="00"; let a=bits[{3,0}];
        bit[4] result="0000"; int hi=1; {let bits=other[0:1]; result[0:hi]=a[0:hi];}''',
        ('RESULT63:0', 'RESULT63:1', 'OTHER31:0', 'OTHER31:1'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1010"; bit[4] result="0000"; int limit=1;
        for int i in [0:limit] {let a=bits[{3,1}]; result[i:i]=a[i:i];}''',
        ('RESULT63:0', 'RESULT63:1'), ['1', '1'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[1:2]; bit[4] result="1111"; int zero=0;
        if(false) {result[1/zero:0:3]=a[1/zero:0:3];}''',
        ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '1', '1', '1'])
    print('Runtime alias range-to-range copy checks passed')


if __name__ == '__main__':
    main()
