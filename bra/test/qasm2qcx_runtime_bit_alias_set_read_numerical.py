#!/usr/bin/env python3
"""Execute runtime index-set reads through static bit aliases using bra."""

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
        for i, j, expected in ((0, 2, ['1', '0', '1']), (-1, -3, ['0', '1', '0'])):
            check_program(bra, declaration + f''' let a=bits[{{3,1,0}}]; int i={i}; int j={j};
                bit[3] pair=a[{{i,j,i}}];''',
                ('PAIR15:0', 'PAIR15:1', 'PAIR15:2'), expected)
        for i in (-4, 3):
            check_program(bra, declaration + f''' let a=bits[{{3,1,0}}]; int i={i};
                bit[2] pair=a[{{0,i}}];''', (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, declaration + ''' let a=bits[{3,1,0}]; uint i=uint(-1);
            bit[1] pair=a[{i}];''', (), [], diagnostic='UINT to INT conversion out of range')
        check_program(bra, declaration + ''' let a=bits[{3,1,0}]; int i=0; int j=2;
            uint count=popcount(a[{i,j,i}]); uint[3] value=uint[3](a[{i,j,i}]);
            bool equal=a[{i,j,i}]=="101";''',
            ('COUNT31', 'VALUE31', 'EQUAL31'), ['2', '5', '1'])
        check_program(bra, declaration + ''' let a=bits[{3,1}]; int total=0;
            for int bits in [0:1] {for bit value in a[{bits,0}] {if(value) {total+=1;}}}''',
            ('TOTAL31',), ['4'])
    check_program(bra, '''bit[1] bits="1"; let a=bits; int i=0;
        bit[3] pair=a[{i,i,0}];''', ('PAIR15:0', 'PAIR15:1', 'PAIR15:2'), ['1', '1', '1'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int i=0; int j=1;
        bits[0:1]=a[{i,j}];''', ('BITS15:0', 'BITS15:1'), ['1', '0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,1}]; int i=0; int j=1;
        int total=0; for bit value in a[{i,j}] {if(value) {bits[1]=1; total+=1;}}''',
        ('TOTAL31',), ['2'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,0}]; int zero=0;
        bit[2] pair="11"; if(false) {pair=a[{1/zero,0}];}''',
        ('PAIR15:0', 'PAIR15:1'), ['1', '1'])
    print('Runtime bit alias index-set read numerical checks passed')


if __name__ == '__main__':
    main()
