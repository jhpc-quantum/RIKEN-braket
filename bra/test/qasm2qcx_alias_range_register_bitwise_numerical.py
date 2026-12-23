#!/usr/bin/env python3
"""Check whole-register bitwise assignments from runtime alias ranges."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for source in ('bit[4] bits="1000";', 'const bit[4] bits="1000";'):
        for operator, expected in (('&=', ['0', '1']), ('|=', ['1', '1']), ('^=', ['1', '0'])):
            check_program(bra, source + ''' bit[2] result="11"; int first=2; int last=3;
                result ''' + operator + ' bits[first:last];', ('RESULT63:0', 'RESULT63:1'), expected)
            check_program(bra, source + ''' bit[2] result="11"; int first=0; int last=2;
                result ''' + operator + ' bits[first:last];', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; int first=3; int last=0;
        bits ^= bits[first:-1:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="1000"; bit[2] result="11"; int zero=0;
        if(false) {result ^= bits[1/zero:0:3];}''', ('RESULT63:0', 'RESULT63:1'), ['1', '1'])
    for source in ('bit[4] bits="1000";', 'const bit[4] bits="1000";'):
        for operator, function in (('&=', lambda x, y: x & y), ('|=', lambda x, y: x | y),
                                   ('^=', lambda x, y: x ^ y)):
            for first, step, last in ((0, 1, 2), (-1, -1, -3), (-3, 2, 1)):
                positions = range(first, last + (1 if step > 0 else -1), step)
                source_bits = [('1000'[-1 - (3, 0, 3)[pos % 3]]) for pos in positions]
                expected = [str(function(int(old), int(value)))
                            for old, value in zip(('1', '0', '1'), source_bits)]
                check_program(bra, source + ''' let a=bits[{{3,0,3}}]; bit[3] result="101";
                    int first={}; int step={}; int last={}; result {} a[first:step:last];'''.format(
                        first, step, last, operator), ('RESULT63:0', 'RESULT63:1', 'RESULT63:2'), expected)
            for first, last in ((0, 1), (3, 4)):
                check_program(bra, source + ''' let a=bits[{{3,0,3}}]; bit[3] result="101";
                    int first={}; int last={}; result {} a[first:last];'''.format(first, last, operator),
                    (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,2,1,0}]; int first=0; int last=3;
        bits ^= a[first:last];''', ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '1'])
    check_program(bra, '''const bit[4] bits="1000"; bit[2] other="00"; let a=bits[{3,0}];
        bit[2] result="00"; int last=1; {let bits=other[0:1]; result |= a[0:last];}''',
        ('RESULT63:0', 'RESULT63:1', 'OTHER31:0', 'OTHER31:1'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1010"; bit[1] result="0"; int limit=1;
        for int i in [0:limit] {let a=bits[{3,1}]; result ^= a[i:i];}''', ('RESULT63',), ['0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[1:2]; bit[2] result="11"; int zero=0;
        if(false) {result ^= a[1/zero:0:3];}''', ('RESULT63:0', 'RESULT63:1'), ['1', '1'])
    print('Runtime alias-range whole-register bitwise checks passed')


if __name__ == '__main__':
    main()
