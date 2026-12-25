#!/usr/bin/env python3
"""Check runtime range copies to runtime ranges through bit aliases."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    bits = tuple('BITS15:{}'.format(i) for i in range(4))
    for declaration, source in (('bit[4] src="1000";', 'src'),
                                ('const bit[4] src="1000";', 'src'),
                                ('bit[4] src="1000"; let s=src[{2,3}];', 's')):
        first, last = (2, 3) if source == 'src' else (0, 1)
        check_program(bra, declaration + f''' bit[4] bits="0000"; let a=bits[{{3,0,1}}];
            int i=0; int j=1; int first={first}; int last={last};
            a[i:j]={source}[first:last];''', bits, ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}];
        int i=0; int j=1; int first=2; int last=3; a[i:j]=bits[first:last];''',
        bits, ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,3}]; bit[2] src="10";
        int i=0; int j=2; int first=0; int last=1; a[i:2:j]=src[first:last];''',
        (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}]; bit[3] src="101";
        int i=0; int j=1; int first=0; int last=2; a[i:j]=src[first:last];''',
        (), [], diagnostic='assertion failed in ASSERT')
    print('Runtime range to alias-range copy checks passed')


if __name__ == '__main__':
    main()
