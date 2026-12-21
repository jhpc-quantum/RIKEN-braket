#!/usr/bin/env python3
"""Execute whole-register copies from runtime ranges through static bit aliases."""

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
    mapping = (3, 1, 3)
    bits = '1000'
    for declaration in (f'bit[4] bits="{bits}";', f'const bit[4] bits="{bits}";'):
        for first, step, last in ((0, 1, 2), (-3, 1, 2), (2, -1, 0), (0, 2, 3), (-1, -1, -3)):
            positions = list(range(first, last + (1 if step > 0 else -1), step))
            expected = [bits[-1 - mapping[position % len(mapping)]] for position in positions]
            outputs = tuple(f'RESULT63:{i}' for i in range(len(expected)))
            check_program(bra, declaration + f''' let a=bits[{{3,1,3}}]; bit[{len(expected)}] result;
                int first={first}; int step={step}; int last={last}; result=a[first:step:last];''',
                outputs, expected)
        for first, step, last in ((0, 0, 2), (2, 1, 0), (-4, 1, 0), (0, 1, 3), (0, 1, 2)):
            check_program(bra, declaration + f''' let a=bits[{{3,1,3}}]; bit[2] result;
                int first={first}; int step={step}; int last={last}; result=a[first:step:last];''',
                (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, declaration + ''' let a=bits[{3,1,3}]; bit[1] result; int first=0; int last=0;
            uint step=uint(-1); result=a[first:step:last];''', ('RESULT63',), ['1'])
        check_program(bra, declaration + ''' let a=bits[{3,1}]; bit[1] result; int total=0;
            for int bits in [0:1] {result=a[bits:bits]; total+=int(result[0]);}''', ('TOTAL31',), ['1'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,2,1,0}]; int first=0; int last=3;
        bits=a[first:last];''', ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[1] bits="1"; let a=bits; bit[2] result; int first=-1; int last=0;
        result=a[first:last];''', ('RESULT63:0', 'RESULT63:1'), ['1', '1'])
    check_program(bra, '''bit[1] bits="1"; let a=bits[{0,0,0}]; bit[3] result; int last=2;
        result=a[0:last];''', ('RESULT63:0', 'RESULT63:1', 'RESULT63:2'), ['1', '1', '1'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,1,0,3,0}]; bit[5] result; int last=4;
        result=a[0:last];''', tuple(f'RESULT63:{i}' for i in range(5)), ['1', '1', '0', '1', '0'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,1}]; bit[1] result;
        uint first=uint(-1); int last=0; result=a[first:-1:last];''',
        (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; bit[1] result="1";
        result=a[int(result[0]):int(result[0])];''', ('RESULT63',), ['0'])
    check_program(bra, '''bit[4] bits="1010"; bit[1] result; int last=1; int total=0;
        for int i in [0:last] {let a=bits[{3,1}]; result=a[i:i]; total+=int(result[0]);}''',
        ('TOTAL31',), ['2'])
    check_program(bra, '''bit[4] bits="1000"; bit[2] other="00"; let a=bits[{3,0}];
        bit[2] result; int last=1; {let bits=other[0:1]; result=a[0:last];}''',
        ('RESULT63:0', 'RESULT63:1', 'OTHER31:0', 'OTHER31:1'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[1:2]; bit[2] result="11"; int zero=0;
        if(false) {result=a[1/zero:0:3];}''', ('RESULT63:0', 'RESULT63:1'), ['1', '1'])
    print('Runtime alias-range register copy numerical checks passed')


if __name__ == '__main__':
    main()
