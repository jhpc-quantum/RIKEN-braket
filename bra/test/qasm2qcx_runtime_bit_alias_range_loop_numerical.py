#!/usr/bin/env python3
"""Execute runtime range loops through static bit aliases."""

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
        check_program(bra, declaration + ''' int first=-4; int last=3; int visits=0; int total=0;
            for bit b in bits[first:last] {visits+=1; if(b) {total+=1;}}''',
            ('VISITS63', 'TOTAL31'), ['8', '4'])
        check_program(bra, declaration + ''' int first=0; int step=3; int last=4; int total=0;
            for bit b in bits[first:step:last] {if(b) {total+=1;}}''', ('TOTAL31',), ['1'])
        check_program(bra, declaration + ''' int first=0; int step=0; int last=3;
            for bit b in bits[first:step:last] {break;}''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[1] bits="1"; int first=-1; int last=0; int visits=0; int total=0;
        for bit b in bits[first:last] {visits+=1; if(b) {total+=1;} bits[0]=0;}''',
        ('VISITS63', 'TOTAL31'), ['2', '1'])
    check_program(bra, '''bit[4] bits="1010"; int zero=0; int total=0;
        if(false) {for bit b in bits[1/zero:0:3] {total+=1;}}''', ('TOTAL31',), ['0'])
    mapping = (3, 1, 3)
    bits = '1000'
    for declaration in (f'bit[4] bits="{bits}";', f'const bit[4] bits="{bits}";'):
        for first, step, last in ((0, 1, 2), (-3, 1, 2), (2, -1, 0), (0, 2, 3)):
            positions = range(first, last + (1 if step > 0 else -1), step)
            values = [int(bits[-1 - mapping[position % len(mapping)]]) for position in positions]
            checksum = 0
            for value in values:
                checksum = checksum * 2 + value
            check_program(bra, declaration + f''' let a=bits[{{3,1,3}}]; int first={first};
                int step={step}; int last={last}; int visits=0; int total=0;
                for bit b in a[first:step:last] {{visits+=1; total=total*2+int(b);}}''',
                ('VISITS63', 'TOTAL31'), [str(len(values)), str(checksum)])
        for first, step, last in ((0, 0, 2), (2, 1, 0), (-4, 1, 0), (0, 1, 3)):
            check_program(bra, declaration + f''' let a=bits[{{3,1,3}}]; int first={first};
                int step={step}; int last={last}; int zero=0;
                for bit b in a[first:step:last] {{int bad=1/zero; break;}}''',
                (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, declaration + ''' let a=bits[{3,1,3}]; int first=0; int last=0;
            uint step=uint(-1); int total=0; for bit b in a[first:step:last] {total+=int(b);}''',
            ('TOTAL31',), ['1'])
        check_program(bra, declaration + ''' let a=bits[{3,1,3}]; int total=0;
            for int bits in [0:1] {for bit b in a[bits:bits] {total+=int(b);}}''', ('TOTAL31',), ['1'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,1,3}]; int first=0; int last=2;
        int visits=0; int total=0; for bit b in a[first:last] {
            if(visits==0) {first=99; last=-99; bits[3]=0;} total+=int(b); visits+=1;}''',
        ('VISITS63', 'TOTAL31', 'FIRST31', 'LAST15'), ['3', '1', '99', '-99'])
    check_program(bra, '''bit[1] bits="1"; let a=bits; int first=-1; int last=0; int total=0;
        for bit b in a[first:last] {total+=int(b); bits[0]=0;}''', ('TOTAL31',), ['1'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,1,0,3,0}]; int last=4; int total=0;
        for bit b in a[0:last] {total+=int(b);}''', ('TOTAL31',), ['3'])
    check_program(bra, '''bit[4] bits="1010"; int last=1; int total=0;
        for int i in [0:last] {let a=bits[{3,1}]; for bit b in a[i:i] {total+=int(b);}}''',
        ('TOTAL31',), ['2'])
    check_program(bra, '''bit[4] bits="1000"; bit[2] other="00"; let a=bits[{3,0}];
        int last=1; int total=0; {let bits=other[0:1]; for bit b in a[0:last] {total+=int(b);}}''',
        ('TOTAL31', 'OTHER31:0', 'OTHER31:1'), ['1', '0', '0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,1,3}]; int last=2; int visits=0;
        for bit b in a[0:last] {visits+=1; if(visits==1) {continue;} break;}''',
        ('VISITS63',), ['2'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[1:2]; int zero=0; int total=0;
        if(false) {for bit b in a[1/zero:0:3] {total+=1;}}''', ('TOTAL31',), ['0'])
    print('Runtime bit alias-range loop numerical checks passed')


if __name__ == '__main__':
    main()
