#!/usr/bin/env python3
"""Execute sized signed integer power expressions through bra (#820)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''int[8] a=-3; int[8] e=3; int r=a**e;
        int[8] n=3**5; array[int[8],2] v={-2,3}; int i=0;
        int x=v[i]**v[1]; int y=(a+1)**(e-1);''',
        ('R1', 'N1', 'X1', 'Y1'), ['-27', '-13', '-8', '4'])
    check_program(bra, 'int[8] a=2; int[8] e=-1; int r=a**e;',
                  (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, 'int[8] a=2; int[8] e=31; int r=a**e;',
                  (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, 'int[8] a=2; int[8] e=-1; int r=7; if(false) {r=a**e;}',
                  ('R1',), ['7'])
    check_program(bra, '''int[8] a=3; a**=5; int[8] s=3; s**=s;
        array[int[8],2] v={3,5}; int i=0; v[i]**=v[1];''',
        ('A1', 'S1', 'V1:0', 'V1:1', 'I1'), ['-13', '27', '-13', '5', '0'])
    check_program(bra, 'int[8] a=2; int[8] e=-1; a**=e;',
                  (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, 'int[8] a=2; int[8] e=31; a**=e;',
                  (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, 'array[int[8],1] v={2}; int i=1; v[i]**=2;',
                  (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, 'int[8] a=2; int[8] e=-1; if(false) {a**=e;}',
                  ('A1',), ['2'])
    print('Sized signed power expression numerical checks passed')


if __name__ == '__main__':
    main()
