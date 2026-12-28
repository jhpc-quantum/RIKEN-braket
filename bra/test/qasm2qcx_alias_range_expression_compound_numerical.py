#!/usr/bin/env python3
"""Check computed runtime-expression bitwise compounds on bit-alias ranges."""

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
    for operator in ('&=', '|=', '^='):
        for pattern in range(16):
            original = [(pattern >> i) & 1 for i in range(4)]
            expected = original.copy()
            for destination, source in ((3, 0), (0, 3)):
                rhs = original[source] ^ 1
                expected[destination] = {'&=': original[destination] & rhs,
                                         '|=': original[destination] | rhs,
                                         '^=': original[destination] ^ rhs}[operator]
            check_program(bra, f'''bit[4] bits="{pattern:04b}"; let a=bits[{{3,0}}];
                int first=0; int last=1; int lo=0; int stride=3; int hi=3;
                a[first:last] {operator} ~bits[lo:stride:hi];''',
                outputs, [str(bit) for bit in expected])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,0,3}]; bit[4] src="1010";
        int first=0; int last=2; int lo=0; int hi=1; a[first:2:last] ^= ~src[lo:hi];''',
        (), [], diagnostic='assertion failed in ASSERT')
    print('Runtime expression bitwise compounds on alias ranges passed')


if __name__ == '__main__':
    main()
