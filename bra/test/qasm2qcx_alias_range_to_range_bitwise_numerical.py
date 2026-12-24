#!/usr/bin/env python3
"""Check the direct-range baseline for range-to-range bitwise assignments."""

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
    print('Direct-range range-to-range bitwise baseline checks passed')


if __name__ == '__main__':
    main()
