#!/usr/bin/env python3
"""Execute runtime single-bit writes through static aliases using bra."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for index, expected in ((0, ['1', '0']), (1, ['0', '1']), (2, ['1', '0']),
                            (-1, ['1', '0']), (-2, ['0', '1']), (-3, ['1', '0'])):
        check_program(bra, f'''bit[4] bits="0000"; let a=bits[{{3,1,3}}];
            int i={index}; a[i]=1;''', ('BITS15:3', 'BITS15:1'), expected)
    for index in (-4, 3):
        check_program(bra, f'''bit[4] bits="0000"; let a=bits[{{3,1,3}}];
            int i={index}; a[i]=1;''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, 'bit[1] bits="0"; let a=bits; int i=-1; a[i]=1;', ('BITS15',), ['1'])
    check_program(bra, 'bit[1] bits="0"; let a=bits; int i=1; a[i]=1;',
                  (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,1}]; uint i=1; a[i]=1;''',
                  ('BITS15:3', 'BITS15:1'), ['0', '1'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,1}];
        uint i=uint(-1); a[i]=1;''', (), [], diagnostic='UINT to INT conversion out of range')
    for operator in ('=', '^=', '|='):
        check_program(bra, '''bit[4] bits="0010"; let a=bits[{3,1}]; int i=0; int j=1;
            a[i]''' + operator + '''a[j];''', ('BITS15:3', 'BITS15:1'), ['1', '1'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,1}]; int i=0;
        bit rhs=0; a[i]&=rhs;''', ('BITS15:3', 'BITS15:1'), ['0', '1'])
    check_program(bra, '''bit[4] bits="0010"; let a=bits[{3,1}]; int i=1;
        a[int(a[i])]=0;''', ('BITS15:3', 'BITS15:1'), ['0', '0'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,1}]; int zero=0;
        if(false) {a[1/zero]=1;}''', ('BITS15:3',), ['0'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,1}]; uint i=uint(-1);
        if(false) {a[i]=1;}''', ('BITS15:3',), ['0'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,1}]; int i=0;
        if(false) {a[i]=1;} a[i]=1;''', ('BITS15:3',), ['1'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,1}]; int zero=0;
        for int j in [1:0] {a[1/zero]=1;}''', ('BITS15:3',), ['0'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,1}];
        for int bits in [0:1] {a[bits]=1;}''', ('BITS15:3', 'BITS15:1'), ['1', '1'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,1}]; int last=1;
        for int bits in [0:last] {a[bits]=1;}''', ('BITS15:3', 'BITS15:1'), ['1', '1'])
    check_program(bra, '''bit[4] bits="0000"; int last=1;
        for int i in [0:last] {let a=bits[{3,1}]; a[i]=1;}''',
        ('BITS15:3', 'BITS15:1'), ['1', '1'])
    check_program(bra, '''bit[4] bits="0000"; int last=2;
        for int i in [0:last] {if(i==1) {continue;} let a=bits[{3,1,0}]; a[i]=1;}''',
        ('BITS15:3', 'BITS15:1', 'BITS15:0'), ['1', '0', '1'])
    check_program(bra, '''bit[4] bits="0000"; int i=0;
        while(i<3) {let a=bits[{3,1}]; a[i]=1; break;}''', ('BITS15:3',), ['1'])
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; x q[0];
        bit[4] bits="0000"; let a=bits[{3,1}]; int i=1; a[i]=measure q[0];''',
        ('BITS15:3', 'BITS15:1'), ['0', '1'])
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; h q[0];
        bit[4] bits="0000"; let a=bits[{3,1}]; int i=99;
        if(false) {a[i]=measure q[0];} h q[0]; bit result=measure q[0];''',
        ('RESULT63',), ['0'])
    check_program(bra, 'bit[129] bits="' + '0'*129
                  + '"; let a=bits[{128,0}]; int i=0; a[i]=1;', ('BITS15:128',), ['1'])
    print('Runtime bit alias write numerical checks passed')


if __name__ == '__main__':
    main()
