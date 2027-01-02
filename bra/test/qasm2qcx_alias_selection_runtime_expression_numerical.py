#!/usr/bin/env python3
"""Check computed runtime expressions assigned through bit-alias selections."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    outputs = tuple(f'BITS15:{i}' for i in range(4))
    for operator in ('=', '&=', '|=', '^='):
        for pattern in (0, 1, 8, 9):
            original = [(pattern >> i) & 1 for i in range(4)]
            expected = original.copy()
            for destination, source in ((3, 0), (0, 3)):
                rhs = original[source] ^ 1
                expected[destination] = {'=': rhs, '&=': original[destination] & rhs,
                                         '|=': original[destination] | rhs,
                                         '^=': original[destination] ^ rhs}[operator]
            for target in ('a[0:1]', 'a[{i,j}]'):
                for rhs in ('~bits[lo:stride:hi]', '~s[i:j]'):
                    check_program(bra, f'''bit[4] bits="{pattern:04b}"; let a=bits[{{3,0}}];
                        let s=bits[{{0,3}}]; int i=0; int j=1; int lo=0; int stride=3; int hi=3;
                        {target} {operator} {rhs};''', outputs, [str(bit) for bit in expected])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,3}]; bit[4] src="1010";
        int i=0; int j=2; int lo=0; int hi=1; a[{i,j}]=~src[lo:hi];''',
        (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}]; bit[4] src="1010";
        int i=0; int j=1; int lo=0; int hi=2; a[{i,j}]=~src[lo:hi];''',
        (), [], diagnostic='assertion failed in ASSERT')
    print('Runtime expressions to alias selections passed')


if __name__ == '__main__':
    main()
