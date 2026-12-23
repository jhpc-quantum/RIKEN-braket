#!/usr/bin/env python3
"""Check the direct-range baseline for static-selection bitwise assignments."""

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
            check_program(bra, source + ''' bit[4] result="1111"; int first=2; int last=3;
                result[1:2] ''' + operator + ' bits[first:last];',
                ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), expected)
            check_program(bra, source + ''' bit[4] result="1111"; int first=0; int last=2;
                result[1:2] ''' + operator + ' bits[first:last];', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; int first=3; int last=2;
        bits[0:1] ^= bits[first:-1:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="1000"; bit[4] result="1111"; int zero=0;
        if(false) {result[0:1] ^= bits[1/zero:0:3];}''',
        ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '1', '1', '1'])
    print('Direct-range static-selection bitwise baseline checks passed')


if __name__ == '__main__':
    main()
