#!/usr/bin/env python3
"""Execute runtime single-bit reads through static aliases using bra."""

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
        for index, expected in ((0, '1'), (1, '0'), (2, '1'), (-1, '1'), (-2, '0'), (-3, '1')):
            check_program(bra, declaration + f' let a=bits[{{3,0,3}}]; int i={index}; bit result=a[i];',
                          ('RESULT63',), [expected])
        for index in (-4, 3):
            check_program(bra, declaration + f' let a=bits[{{3,0,3}}]; int i={index}; bit result=a[i];',
                          (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, 'bit[1] bits="1"; let a=bits; int i=-1; bit result=a[i];',
                  ('RESULT63',), ['1'])
    check_program(bra, 'bit[1] bits="1"; let a=bits; int i=1; bit result=a[i];',
                  (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,0}]; uint i=1;
        bit result=a[i];''', ('RESULT63',), ['0'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,0}]; uint i=uint(-1);
        bit result=a[i];''', (), [], diagnostic='UINT to INT conversion out of range')
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,0}]; int i=0;
        bits[3]=0; bit result=a[i];''', ('RESULT63',), ['0'])
    check_program(bra, '''bit[4] bits="1010"; int i=0; int last=1; int total=0;
        for int j in [0:last] {let a=bits[{3,0}]; if(a[i]) {total+=1;}}
    ''', ('TOTAL31',), ['2'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,0}]; int zero=0;
        bit result=1; if(false) {result=a[1/zero];}''', ('RESULT63',), ['1'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,0}]; int zero=0;
        bool guard=false; bool result=guard && bool(a[1/zero]);''', ('RESULT63',), ['0'])
    for declaration in ('bit[4] bits="1010";', 'const bit[4] bits="1010";'):
        check_program(bra, declaration + ''' let a=bits[{3,0}]; int total=0;
            for int bits in [0:1] {if(a[bits]) {total+=1;}}''', ('TOTAL31',), ['1'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,0}]; int i=0;
        bit result=a[int(a[i])];''', ('RESULT63',), ['0'])
    check_program(bra, '''bit[4] bits="1010"; let left=bits[{3,0}]; let right=bits[{0,3}];
        int i=0; bit first=left[i]; bit second=right[i];''', ('FIRST31', 'SECOND63'), ['1', '0'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,0}]; int i=0;
        if(false) {bit skipped=a[i];} bit result=a[i];''', ('RESULT63',), ['1'])
    check_program(bra, 'const bit[129] bits="' + '1' + '0'*128
                  + '"; let a=bits[{128,0}]; int i=0; bit result=a[i];', ('RESULT63',), ['1'])
    print('Runtime bit alias read numerical checks passed')


if __name__ == '__main__':
    main()
