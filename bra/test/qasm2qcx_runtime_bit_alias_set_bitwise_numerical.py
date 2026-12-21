#!/usr/bin/env python3
"""Execute bitwise assignments through runtime bit-alias index sets."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for operator, expected in (('&=', ['0', '0']), ('|=', ['1', '1']), ('^=', ['1', '1'])):
        check_program(bra, f'''bit[4] bits="1000"; int i=0; int j=3;
            bits[{{i,j}}] {operator} bits[{{j,i}}];''', ('BITS15:0', 'BITS15:3'), expected)
        check_program(bra, f'''bit[4] bits="1000"; int i=3; int j=-1; int zero=0;
            bits[{{i,j}}] {operator} bits[{{1/zero,0}}];''', (), [],
            diagnostic='assertion failed in ASSERT')
        check_program(bra, f'''bit[4] bits="1010"; int zero=0;
            if(false) {{bits[{{1/zero,0}}] {operator} bits[{{1/zero,0}}];}}''',
            ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['0', '1', '0', '1'])
        for initial in (0, 1, 8, 9):
            low, high = initial & 1, (initial >> 3) & 1
            if operator == '&=':
                result = low & high
            elif operator == '|=':
                result = low | high
            else:
                result = low ^ high
            check_program(bra, f'''bit[4] bits="{initial:04b}"; let a=bits[{{3,1,0}}];
                int i=0; uint j=2; a[{{i,j}}] {operator} a[{{j,i}}];''',
                ('BITS15:0', 'BITS15:3'), [str(result), str(result)])
        check_program(bra, f'''bit[4] bits="1010"; let a=bits[{{3,1,3}}];
            int i=0; int j=2; int zero=0; a[{{i,j}}] {operator} bits[{{1/zero,0}}];''',
            (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, f'''bit[4] bits="1010"; let a=bits[{{3,1}}]; int bad=2;
            a[{{bad,0}}] {operator} "11";''', (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, f'''bit[4] bits="1010"; let a=bits[{{3,1}}]; uint bad=uint(-1);
            a[{{bad}}] {operator} "1";''', (), [], diagnostic='UINT to INT conversion out of range')
        check_program(bra, f'''bit[4] bits="1000"; let a=bits[{{3,0}}]; int zero=0;
            if(false) {{a[{{1/zero,0}}] {operator} "11";}}''',
            ('BITS15:0', 'BITS15:3'), ['0', '1'])
    check_program(bra, '''bit[1] bits="1"; let a=bits; int i=-1; a[{i}]^="1";''', ('BITS15',), ['0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,1,3}]; int i=-3; int j=-2;
        a[{i,j}]^="11";''', ('BITS15:1', 'BITS15:3'), ['1', '0'])
    check_program(bra, '''bit[1] bits="1"; let a=bits[{0,0}]; int i=0; int j=1;
        a[{i,j}]^="11";''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; int last=1;
        for int i in [0:last] {let a=bits[{3,1}]; a[{i}]^="1";}''',
        ('BITS15:1', 'BITS15:3'), ['1', '1'])
    check_program(bra, '''bit[4] bits="1000"; let first=bits[{3,1,0}]; let a=first[{2,0}];
        for int bits in [0:0] {a[{bits,1}]^="11";}''', ('BITS15:0', 'BITS15:3'), ['1', '0'])
    check_program(bra, '''bit[4] bits="1000"; bit[2] other="00"; let a=bits[{3,0}]; int i=0; int j=1;
        {let bits=other[0:1]; a[{i,j}]^="11";}''',
        ('BITS15:0', 'BITS15:3', 'OTHER31:0', 'OTHER31:1'), ['1', '0', '0', '0'])
    print('Runtime bit alias-set bitwise assignment numerical checks passed')


if __name__ == '__main__':
    main()
