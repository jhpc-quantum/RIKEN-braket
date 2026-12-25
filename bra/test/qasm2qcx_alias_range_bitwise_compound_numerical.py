#!/usr/bin/env python3
"""Check bitwise compounds on runtime ranges through bit aliases."""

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
        for pattern in range(16):
            original = [(pattern >> i) & 1 for i in range(4)]
            expected = original.copy()
            for dst, src in ((3, 0), (0, 3)):
                if operator == '&=':
                    expected[dst] = original[dst] & original[src]
                elif operator == '|=':
                    expected[dst] = original[dst] | original[src]
                else:
                    expected[dst] = original[dst] ^ original[src]
            check_program(bra, f'''bit[4] bits="{pattern:04b}"; let a=bits[{{3,0,1}}];
                int first=0; int last=1; a[first:last] {operator} bits[{{0,3}}];''',
                outputs, [str(bit) for bit in expected])
    print('Runtime alias-range bitwise compound checks passed')


if __name__ == '__main__':
    main()
