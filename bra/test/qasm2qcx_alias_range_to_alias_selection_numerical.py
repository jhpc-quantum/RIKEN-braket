#!/usr/bin/env python3
"""Check runtime alias-range sources assigned to bit-alias selections."""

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
                rhs = original[source]
                expected[destination] = {'=': rhs, '&=': original[destination] & rhs,
                                         '|=': original[destination] | rhs,
                                         '^=': original[destination] ^ rhs}[operator]
            for target in ('a[0:1]', 'a[{i,j}]'):
                check_program(bra, f'''bit[4] bits="{pattern:04b}"; let a=bits[{{3,0}}];
                    let s=bits[{{0,3}}]; int i=0; int j=1; int first=0; int last=1;
                    {target} {operator} s[first:last];''', outputs, [str(bit) for bit in expected])
    for declaration in ('bit[4] src="1000";', 'const bit[4] src="1000";'):
        check_program(bra, declaration + ''' let s=src[{3,3}]; bit[4] bits="0000";
            let a=bits[{3,0}]; int i=0; int j=1; int first=0; int last=1;
            a[{i,j}]=s[first:last];''', outputs, ['1', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,3}]; bit[4] src="1000";
        let s=src[{3,0}]; int i=0; int j=2; int first=0; int last=1;
        a[{i,j}]=s[first:last];''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0}]; bit[4] src="1000";
        let s=src[{3,0,3}]; int i=0; int j=1; int first=0; int last=2;
        a[{i,j}]=s[first:last];''', (), [], diagnostic='assertion failed in ASSERT')
    print('Runtime alias ranges to alias selections passed')


if __name__ == '__main__':
    main()
