#!/usr/bin/env python3
"""Execute sized signed division and remainder expressions with bra (#802)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    width = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    minimum = qasm2qcx.QASM2QCXConverter.QCX_INT_MIN

    for left, right, quotient, remainder in ((-7, 3, -2, -1), (7, -3, -2, 1),
                                              (-7, -3, 2, -1), (7, 3, 2, 1)):
        source = (f'const int[8] A={left}; const int[8] B={right}; '
                  f'const int Q=A/B; const int R=A%B; '
                  f'int[8] a={left}; int[16] b={right}; '
                  'int q=a/b; int r=a%b; int cq=Q; int cr=R;')
        check_program(bra, source, ('Q1', 'R1', 'CQ3', 'CR3'),
                      [str(quotient), str(remainder), str(quotient), str(remainder)])

    check_program(bra, '''int[1] a=-1; int[8] b=-1; int q=a/b; int r=a%b;
        int[8] c=-128; int n=c/b; int[8] narrow=c/b;''',
                  ('Q1', 'R1', 'N1', 'NARROW63'), ['1', '0', '128', '-128'])
    check_program(bra, '''array[int[8],2] v={-7,3}; int i=0; int j=-1; int[8] a=10;
        int q=(v[i]+a)/v[j]; int r=v[i]%v[j]; a+=v[i]/v[j];
        v[j]=v[i]%v[j];''', ('Q1', 'R1', 'A1', 'V1:1'), ['1', '-1', '8', '-1'])
    check_program(bra, f'int[{width}] a={minimum}; int[8] b=-1; int r=a%b;', ('R1',), ['0'])
    check_program(bra, f'''int[{width}] a={minimum}; int[8] b=-1; int[8] zero=0; int r=4;
        if(false) {{r=a/b; r=a%zero;}} bool safe=true || (a/zero>0);''',
                  ('R1', 'SAFE15'), ['4', '1'])
    for operator, diagnostic in (('/', 'integer division by zero'),
                                 ('%', 'integer remainder by zero')):
        check_program(bra, f'int[8] a=1; int[8] b=0; int r=a{operator}b;',
                      (), [], diagnostic=diagnostic)
    check_program(bra, f'int[{width}] a={minimum}; int[8] b=-1; int r=a/b;',
                  (), [], diagnostic='integer division overflow')
    check_program(bra, 'array[int[8],2] v={1,2}; int i=2; int[8] b=1; int r=v[i]/b;',
                  (), [], diagnostic='assertion failed in ASSERT')
    print('Sized signed division and remainder numerical checks passed')


if __name__ == '__main__':
    main()
