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
    for declaration in ('bit[4] bits="1000";', 'const bit[4] bits="1000";'):
        for first, step, last in ((0, 1, 2), (-3, 1, 2), (2, -1, 0), (0, 2, 2)):
            positions = list(range(first, last + (1 if step > 0 else -1), step))
            expected = ['1000'[-1 - (3, 1, 3)[p % 3]] for p in positions]
            names = tuple('RESULT63:{}'.format(i) for i in range(len(positions)))
            check_program(bra, declaration + ''' let a=bits[{{3,1,3}}];
                int first={}; int step={}; int last={}; bit[{}] result=a[first:step:last];'''.format(
                    first, step, last, len(positions)), names, expected)
        check_program(bra, declaration + ''' let a=bits[{3,1}]; int first=0; int last=0;
            uint step=uint(-1); bit[1] result=a[first:step:last];''', ('RESULT63',), ['1'])
        for first, step, last in ((0, 0, 1), (0, 1, 2), (3, 1, 3)):
            check_program(bra, declaration + ''' let a=bits[{{3,1}}]; int first={}; int step={};
                int last={}; bit[2] result=a[first:step:last];'''.format(first, step, last),
                (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int first=0; int last=1;
        bit[2] result=a[first:last]; bits[3]=0;''', ('RESULT63:0', 'RESULT63:1'), ['1', '0'])
    check_program(bra, '''bit[4] bits="1010"; int limit=1; int total=0;
        for int i in [0:limit] {let a=bits[{3,1}]; bit[1] saved=a[i:i];
            total=total*2+int(saved[0]); bits[1]=0;}''', ('TOTAL31',), ['2'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int first=0; int last=1; int total=0;
        {bit[2] a=a[first:last]; total=int(uint[2](a)); a="00";}
        bit[2] result; result=a[first:last];''',
        ('TOTAL31', 'RESULT63:0', 'RESULT63:1'), ['1', '1', '0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int last=1; int total=0;
        {bit[2] bits=a[0:last]; total=int(uint[2](bits));}''', ('TOTAL31',), ['1'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int zero=0; int total=0;
        if(false) {bit[2] saved=a[1/zero:0:1]; total=1;}''', ('TOTAL31',), ['0'])
    print('Runtime alias-range initializer checks passed')


if __name__ == '__main__':
    main()
