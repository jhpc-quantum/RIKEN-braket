#!/usr/bin/env python3
"""Execute supported signed iterator set promotions through bra (#824)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''int[16] wide=130; int raw=4; uint[7] u=5; int total=0;
        for int[8] i in {int[8](wide+0),1+2,raw,u} {total+=i;}''',
        ('TOTAL31',), ['-114'])
    check_program(bra, '''int raw=128; int total=0;
        for int[8] i in {raw} {total+=i;}''',
        (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''int a=1; int total=0;
        for int[8] i in {int[8](a),int[8](a+1)} {total=10*total+i; a=9;}''',
        ('TOTAL31', 'A1'), ['12', '9'])
    check_program(bra, '''int first=1; int later=128; int total=0;
        for int[8] i in {first,later} {total+=i; break;}''', ('TOTAL31',), ['1'])
    check_program(bra, '''int raw=128; int total=7;
        if(false) {for int[8] i in {raw} {total+=i;}}''', ('TOTAL31',), ['7'])
    prefix = 'array[int[8],1] a={1}; int i=2; int zero=0; '
    for values, diagnostic in (('int[8](a[i]),int[8](1/zero)', 'assertion failed in ASSERT'),
                               ('int[8](1/zero),int[8](a[i])', 'integer division by zero')):
        check_program(bra, prefix + f'for int[8] item in {{{values}}} {{}}',
                      (), [], diagnostic=diagnostic)
    check_program(bra, '''int[16] wide=1; int total=0;
        for int[8] i in [0:1] {for int[8] j in {int[8](wide+i)} {total+=j;}}''',
        ('TOTAL31',), ['3'])
    print('Signed iterator set promotion numerical checks passed')


if __name__ == '__main__':
    main()
