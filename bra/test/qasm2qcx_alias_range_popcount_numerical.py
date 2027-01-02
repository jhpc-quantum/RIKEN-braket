#!/usr/bin/env python3
"""Check popcount on runtime ranges through bit aliases."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    expressions = (('s[first:last]', 1), ('~s[first:last]', 1),
                   ('s[first:last] << 1', 1), ('s[first:last] >> 1', 0),
                   ('rotl(s[first:last],1)', 1), ('s[first:last] ^ "10"', 2),
                   ('(~s[first:last]) ^ (s[first:last] | "01")', 2))
    for declaration in ('bit[4] src="1000";', 'const bit[4] src="1000";'):
        for expression, expected in expressions:
            check_program(bra, declaration + f''' let s=src[{{3,0,3}}]; int first=0; int last=1;
                uint n=popcount({expression});''', ('N1',), [str(expected)])
        check_program(bra, declaration + ''' let s=src[{3,0,3}]; int first=0; int last=2;
            uint n=popcount(s[first:last]);''', ('N1',), ['2'])
    print('Runtime alias-range popcount checks passed')


if __name__ == '__main__':
    main()
