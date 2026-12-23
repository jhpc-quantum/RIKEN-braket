#!/usr/bin/env python3
"""Check copies from runtime alias ranges to static destination selections."""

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
        check_program(bra, source + ''' bit[4] result="0000"; int first=2; int last=3;
            result[{3,0}]=bits[first:last];''',
            ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '0', '0', '0'])
        check_program(bra, source + ''' bit[4] result; int first=0; int last=2;
            result[0:1]=bits[first:last];''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; int first=2; int last=3;
        bits[{3,0}]=bits[first:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1000"; bit[4] result="1111"; int zero=0;
        if(false) {result[0:1]=bits[1/zero:0:3];}''',
        ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '1', '1', '1'])
    for source in ('bit[4] bits="1000";', 'const bit[4] bits="1000";'):
        for target, expected in (('result[1:2]', ['0', '0', '1', '0']),
                                 ('result[{3,0}]', ['1', '0', '0', '0']),
                                 ('result[3:-1:2]', ['0', '0', '1', '0'])):
            check_program(bra, source + ''' let a=bits[{3,0,3}]; bit[4] result="0000";
                int first=1; int last=2; ''' + target + '=a[first:last];',
                tuple('RESULT63:{}'.format(i) for i in range(4)), expected)
        check_program(bra, source + ''' let a=bits[{3,0,3}]; bit[4] result;
            int first=0; int last=2; result[0:1]=a[first:last];''',
            (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, source + ''' let a=bits[{3,0,3}]; bit[4] result;
            int first=3; int last=4; result[0:1]=a[first:last];''',
            (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int first=0; int last=1;
        bits[{0,3}]=a[first:last];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1000"; bit[4] result="0000"; let a=bits[{3,0,3}];
        int first=-1; int step=-1; int last=-3; result[{3,1,0}]=a[first:step:last];''',
        ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="1000"; bit[2] other="00"; bit[4] result="0000";
        let a=bits[{3,0}]; int last=1; {let bits=other[0:1]; result[1:2]=a[0:last];}''',
        ('RESULT63:1', 'RESULT63:2', 'OTHER31:0', 'OTHER31:1'), ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; bit[4] result;
        int first=0; int step=0; int last=1; result[0:1]=a[first:step:last];''',
        (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1010"; bit[4] result="0000"; int limit=1;
        for int i in [0:limit] {let a=bits[{3,1}]; result[0:0]=a[i:i];}''',
        ('RESULT63:0', 'RESULT63:1'), ['1', '0'])
    check_program(bra, '''bit[4] bits="1010"; bit[4] result="1111"; let a=bits[1:2]; int zero=0;
        if(false) {result[0:1]=a[1/zero:0:3];}''',
        ('RESULT63:0', 'RESULT63:1', 'RESULT63:2', 'RESULT63:3'), ['1', '1', '1', '1'])
    print('Runtime alias-range static destination checks passed')


if __name__ == '__main__':
    main()
