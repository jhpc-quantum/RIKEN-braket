#!/usr/bin/env python3
"""Execute the direct-register baseline for runtime alias-range initializers."""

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
        check_program(bra, declaration + ''' int first=1; int last=2;
            bit[2] result=bits[first:last];''', ('RESULT63:0', 'RESULT63:1'), ['1', '0'])
        check_program(bra, declaration + ''' int first=-1; int last=3;
            bit[5] result=bits[first:last];''',
            ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3', 'RESULT63:4'),
            ['1', '0', '1', '0', '1'])
        check_program(bra, declaration + ''' int first=0; int last=2;
            bit[2] result=bits[first:last];''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] flags="1001"; int first=3; int step=-1; int last=2; int total=0;
        {bit[2] saved=flags[first:step:last]; flags[3]=0; total=int(uint[2](saved));}''',
        ('TOTAL31', 'FLAGS31:3'), ['1', '0'])
    check_program(bra, '''bit[4] bits="1010"; int zero=0; int total=0;
        if(false) {bit[2] saved=bits[1/zero:0:3]; total=1;}''', ('TOTAL31',), ['0'])
    print('Runtime bit-range initializer baseline checks passed')


if __name__ == '__main__':
    main()
