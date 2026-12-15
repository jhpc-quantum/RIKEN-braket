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
    native = qasm2qcx.QASM2QCXConverter.QCX_INT_MAX.bit_length() + 1
    minimum = qasm2qcx.QASM2QCXConverter.QCX_INT_MIN
    for width, initial, exponent, expected in ((1, -1, 2, -1), (8, -2, 7, -128),
                                                (8, -2, 8, 0), (native, minimum, 1, minimum),
                                                (native, minimum, 0, 1)):
        source = (f'int[{width}] a={initial}; int e={exponent}; int r=a**e; '
                  'a**=e;')
        result = initial ** exponent
        check_program(bra, source, ('R1', 'A1'), [str(result), str(expected)])
    check_program(bra, '''int[8] b=2; int[8] e=3; int r=b**e**2;
        array[int[8],2] v={2,3}; int i=0; v[i+1]**=v[i];''',
        ('R1', 'V1:0', 'V1:1', 'I1'), ['512', '2', '9', '0'])
    prefix = 'array[int[8],1] v={2}; int i=1; int[8] e=-1; '
    check_program(bra, prefix + 'v[i]**=e;', (), [], diagnostic='assertion failed in ASSERT')
    prefix = 'array[int[8],1] v={2}; int i=1; int zero=0; '
    check_program(bra, prefix + 'v[i]**=(1/zero);', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, prefix + 'int r=(1/zero)**v[i];', (), [], diagnostic='integer division by zero')
    check_program(bra, 'array[int[8],1] v={2}; int i=0; v[i]**=-1;',
                  (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, 'int[8] a=2; int[8] e=-1; '
                  'bool b=true || (a**e>0); if(false) {a**=e;}',
                  ('A1', 'B1'), ['2', '1'])
    print('Sized signed power expression numerical checks passed')


if __name__ == '__main__':
    main()
