#!/usr/bin/env python3
"""Check shift compounds on runtime ranges through bit aliases."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    outputs = ('BITS15:0', 'BITS15:3')
    for operator in ('<<=', '>>='):
        for initial in (0, 1, 8, 9):
            old = ((initial >> 3) & 1) | ((initial & 1) << 1)
            for distance in (0, 1, 2, 3):
                result = ((old << distance) & 3 if operator == '<<=' else old >> distance)
                check_program(bra, f'''bit[4] bits="{initial:04b}"; let a=bits[{{3,0}}];
                    int first=0; int last=1; uint n={distance}; a[first:last] {operator} n;''',
                    outputs, [str((result >> 1) & 1), str(result & 1)])
        check_program(bra, f'''bit[4] bits="1000"; let a=bits[{{3,0,3}}];
            int first=0; int last=2; int zero=0; a[first:2:last] {operator} 1/zero;''',
            (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int first=0; int last=1;
        a[first:last] <<= int(a[first]);''', outputs, ['1', '0'])
    print('Runtime alias-range shift checks passed')


if __name__ == '__main__':
    main()
