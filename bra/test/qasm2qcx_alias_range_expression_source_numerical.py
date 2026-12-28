#!/usr/bin/env python3
"""Check runtime alias-range leaves in register expressions."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    for declaration in ('bit[4] src="1000";', 'const bit[4] src="1000";'):
        check_program(bra, declaration + ''' let s=src[{3,0,3}]; bit[2] result;
            int first=0; int last=1; result=~s[first:last];''',
            ('RESULT63:0', 'RESULT63:1'), ['0', '1'])
        check_program(bra, declaration + ''' let s=src[{3,0,3}]; bit[4] flags="0000";
            let a=flags[{3,0}]; int first=0; int last=1; a[first:last]=~s[first:last];''',
            ('FLAGS31:0', 'FLAGS31:3'), ['1', '0'])
        check_program(bra, declaration + ''' let s=src[{3,3}]; bit[2] result="11";
            int first=0; int last=1; result=~s[first:last];''',
            ('RESULT63:0', 'RESULT63:1'), ['0', '0'])
    check_program(bra, '''bit[4] bits="1000"; let s=bits[{3,0}]; let a=bits[{3,0}];
        int first=0; int last=1; a[first:last] ^= ~s[first:last];''',
        ('BITS15:0', 'BITS15:3'), ['1', '1'])
    print('Runtime alias-range expression source checks passed')


if __name__ == '__main__':
    main()
