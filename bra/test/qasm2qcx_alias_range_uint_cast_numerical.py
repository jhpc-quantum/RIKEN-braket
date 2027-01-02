#!/usr/bin/env python3
"""Check UINT casts of runtime ranges through bit aliases."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    expressions = (('s[first:last]', 1), ('~s[first:last]', 2),
                   ('s[first:last] << 1', 2), ('rotl(s[first:last],1)', 2),
                   ('(~s[first:last]) ^ (s[first:last] | "01")', 3))
    for declaration in ('bit[4] src="1000";', 'const bit[4] src="1000";'):
        for expression, expected in expressions:
            check_program(bra, declaration + f''' let s=src[{{3,0,3}}]; int first=0; int last=1;
                uint[2] n=uint[2]({expression});''', ('N1',), [str(expected)])
        check_program(bra, declaration + ''' let s=src[{3,0,3}]; int first=0; int last=2;
            uint[3] n=uint[3](s[first:last]);''', ('N1',), ['5'])
        check_program(bra, declaration + ''' let s=src[{3,0,3}]; int first=0; int last=2;
            int[3] n=int[3](s[first:last]);''', ('N1',), ['-3'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0,3}]; int first=0; int last=2;
        uint[2] n=uint[2](s[first:last]);''', (), [], diagnostic='assertion failed in ASSERT')
    print('Runtime alias-range UINT cast checks passed')


if __name__ == '__main__':
    main()
