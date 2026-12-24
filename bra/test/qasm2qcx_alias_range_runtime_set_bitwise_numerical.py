#!/usr/bin/env python3
"""Check the direct-range baseline for runtime index-set bitwise assignments."""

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
    print('Direct-range runtime index-set bitwise baseline checks passed')


if __name__ == '__main__':
    main()
