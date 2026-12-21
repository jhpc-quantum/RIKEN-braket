#!/usr/bin/env python3
"""Execute the direct-register baseline for runtime alias-range copies."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for declaration in ('bit[4] bits="1010";', 'const bit[4] bits="1010";'):
        check_program(bra, declaration + ''' bit[2] result; int first=1; int last=2;
            result=bits[first:last];''', ('RESULT63:0', 'RESULT63:1'), ['1', '0'])
        check_program(bra, declaration + ''' bit[5] result; int first=-1; int last=3;
            result=bits[first:last];''',
            ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3', 'RESULT63:4'),
            ['1', '0', '1', '0', '1'])
        check_program(bra, declaration + ''' bit[2] result; int first=0; int last=2;
            result=bits[first:last];''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; int first=3; int step=-1; int last=0;
        bits=bits[first:step:last];''', ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'),
        ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1010"; bit[2] result="11"; int zero=0;
        if(false) {result=bits[1/zero:0:3];}''', ('RESULT63:0', 'RESULT63:1'), ['1', '1'])
    print('Runtime bit-range copy baseline checks passed')


if __name__ == '__main__':
    main()
