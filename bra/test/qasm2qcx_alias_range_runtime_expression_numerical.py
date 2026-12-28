#!/usr/bin/env python3
"""Check runtime register expressions assigned to runtime alias ranges."""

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
    for expression, expected in (('~bits[first:last]', ['1', '0', '0', '1']),
                                 ('src[first:last] << 1', ['0', '0', '0', '0']),
                                 ('src[first:last] ^ bits[other:upper]', ['0', '0', '0', '0']),
                                 ('rotl(src[first:last], 1)', ['0', '0', '0', '1'])):
        check_program(bra, f'''bit[4] bits="1000"; let a=bits[{{3,0}}]; bit[4] src="1010";
            int first=0; int last=1; int other=2; int upper=3; a[first:last]={expression};''',
            outputs, expected)
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,3}]; bit[4] src="1010";
        int first=0; int last=2; int lo=0; int hi=1; a[first:2:last]=~src[lo:hi];''',
        (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}]; bit[4] src="1010";
        int first=0; int last=1; int lo=0; int hi=2; a[first:last]=~src[lo:hi];''',
        (), [], diagnostic='assertion failed in ASSERT')
    print('Runtime expressions to alias-range destination checks passed')


if __name__ == '__main__':
    main()
