#!/usr/bin/env python3
"""Check ordinary arithmetic operand execution order with bra (#806)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    prefix = 'array[int,1] v={1}; int i=2; int z=0; '
    for left, right, diagnostic in (('(1/z)', 'v[i]', 'integer division by zero'),
                                    ('v[i]', '(1/z)', 'assertion failed in ASSERT')):
        for operator in ('+', '-', '*', '/', '%'):
            source = prefix + f'int r={left}{operator}{right};'
            check_program(bra, source, (), [], diagnostic=diagnostic)

    check_program(bra, '''array[int,3] v={12,5,3}; int i=0; int j=1; int k=2;
        int a=(v[i]-v[j])-v[k]; int b=v[i]/(v[j]-v[k]);
        int c=(v[i]+v[j])%v[k];''', ('A1', 'B1', 'C1'), ['4', '6', '2'])
    check_program(bra, '''int a=5; int b=2; a=(a+3)*(b+1);''', ('A1',), ['24'])
    check_program(bra, prefix + '''int r=7; if(false) {r=(1/z)+v[i];}
        bool x=false && ((1/z)+v[i]>0); bool y=true || ((1/z)+v[i]>0);''',
                  ('R1', 'X1', 'Y1'), ['7', '0', '1'])
    print('Ordinary arithmetic evaluation-order numerical checks passed')


if __name__ == '__main__':
    main()
