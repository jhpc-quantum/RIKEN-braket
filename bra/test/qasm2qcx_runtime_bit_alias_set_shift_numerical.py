#!/usr/bin/env python3
"""Execute shift assignments through runtime bit-alias index sets."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for operator in ('<<=', '>>='):
        for distance in (0, 1, 2, 3):
            selected = 2  # bits[{0,3}] from "1000", least-significant entry first.
            expected = ((selected << distance) & 3 if operator == '<<='
                        else selected >> distance)
            check_program(bra, f'''bit[4] bits="1000"; int i=0; int j=3; uint count={distance};
                bits[{{i,j}}] {operator} count;''', ('BITS15:0', 'BITS15:3'),
                [str(expected & 1), str((expected >> 1) & 1)])
        check_program(bra, f'''bit[4] bits="1000"; int i=3; int j=-1; int zero=0;
            bits[{{i,j}}] {operator} 1/zero;''', (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, f'''bit[4] bits="1000"; int i=0; int j=3; int count=-1;
            bits[{{i,j}}] {operator} count;''', (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, f'''bit[4] bits="1000"; int zero=0;
            if(false) {{bits[{{1/zero,0}}] {operator} 1/zero;}}''',
            ('BITS15:0', 'BITS15:3'), ['0', '1'])
        for initial in (0, 1, 8, 9):
            old = ((initial >> 3) & 1) | ((initial & 1) << 1)
            for distance in (0, 1, 2, 3):
                result = ((old << distance) & 3 if operator == '<<='
                          else old >> distance)
                check_program(bra, f'''bit[4] bits="{initial:04b}"; let a=bits[{{3,1,0}}];
                    int i=-3; uint j=2; uint count={distance}; a[{{i,j}}] {operator} count;''',
                    ('BITS15:3', 'BITS15:0'), [str(result & 1), str((result >> 1) & 1)])
        check_program(bra, f'''bit[4] bits="1000"; let a=bits[{{3,1,3}}];
            int i=0; int j=2; int zero=0; a[{{i,j}}] {operator} 1/zero;''',
            (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, f'''bit[4] bits="1000"; let a=bits[{{3,1}}]; int i=0; int count=-1;
            a[{{i,1}}] {operator} count;''', (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, f'''bit[4] bits="1000"; let a=bits[{{3,1}}]; uint i=uint(-1);
            a[{{i}}] {operator} 1;''', (), [], diagnostic='UINT to INT conversion out of range')
        check_program(bra, f'''bit[4] bits="1000"; let a=bits[{{3,1}}]; int zero=0;
            if(false) {{a[{{1/zero,0}}] {operator} 1/zero;}}''',
            ('BITS15:1', 'BITS15:3'), ['0', '1'])
        check_program(bra, f'''bit[4] bits="1000"; let a=bits[{{3,0}}]; int i=0; int j=1;
            uint count=uint(-1); a[{{i,j}}] {operator} count;''',
            ('BITS15:0', 'BITS15:3'), ['0', '0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int i=0; int j=1;
        a[{i,j}] <<= int(a[i]);''', ('BITS15:0', 'BITS15:3'), ['1', '0'])
    check_program(bra, '''bit[1] bits="1"; let a=bits; int i=-1; a[{i}] >>= 1;''', ('BITS15',), ['0'])
    check_program(bra, '''bit[1] bits="1"; let a=bits[{0,0}]; int i=0; int j=1;
        a[{i,j}] <<= 1;''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1010"; int last=1;
        for int i in [0:last] {let a=bits[{3,1}]; a[{i}] <<= 1;}''',
        ('BITS15:1', 'BITS15:3'), ['0', '0'])
    check_program(bra, '''bit[4] bits="1000"; let first=bits[{3,1,0}]; let a=first[{2,0}];
        for int bits in [0:0] {a[{bits,1}] >>= 1;}''', ('BITS15:0', 'BITS15:3'), ['1', '0'])
    check_program(bra, '''bit[4] bits="1000"; bit[2] other="00"; let a=bits[{3,0}]; int i=0; int j=1;
        {let bits=other[0:1]; a[{i,j}] <<= 1;}''',
        ('BITS15:0', 'BITS15:3', 'OTHER31:0', 'OTHER31:1'), ['1', '0', '0', '0'])
    print('Runtime bit alias-set shift assignment numerical checks passed')


if __name__ == '__main__':
    main()
