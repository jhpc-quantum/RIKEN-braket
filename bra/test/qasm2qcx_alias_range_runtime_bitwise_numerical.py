#!/usr/bin/env python3
"""Check bitwise compounds between runtime ranges through bit aliases."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    outputs = tuple('BITS15:{}'.format(i) for i in range(4))
    for operator in ('&=', '|=', '^='):
        for pattern in (0, 1, 8, 9, 10, 15):
            original = [(pattern >> i) & 1 for i in range(4)]
            expected = original.copy()
            for dst, src in ((3, 0), (0, 3)):
                expected[dst] = {'&=': original[dst] & original[src],
                                 '|=': original[dst] | original[src],
                                 '^=': original[dst] ^ original[src]}[operator]
            for declaration, source in (('', 'bits'), ('let s=bits[{0,3}];', 's')):
                # The named-register source selects positions 0 and 3 via a
                # runtime stride; the alias selects the same two positions.
                rhs = 'bits[first:stride:last]' if source == 'bits' else 's[i:j]'
                check_program(bra, f'''bit[4] bits="{pattern:04b}"; let a=bits[{{3,0}}];
                    {declaration} int i=0; int j=1; int first=0; int stride=3; int last=3;
                    a[i:j] {operator} {rhs};''', outputs, [str(bit) for bit in expected])
    print('Runtime alias-range bitwise range-copy checks passed')


if __name__ == '__main__':
    main()
