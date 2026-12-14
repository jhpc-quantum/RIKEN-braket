#!/usr/bin/env python3
"""Execute sized signed compound division and remainder with bra (#804)."""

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
        source = (f'int[8] a={left}; int[16] b={right}; int[8] q=a; int[8] r=a; '
                  f'array[int[8],2] v={{{left},{right}}}; int i=0; int j=-1; '
                  'q/=b; r%=b; v[i]/=v[j];')
        check_program(bra, source, ('Q1', 'R1', 'V1:0', 'V1:1'),
                      [str(quotient), str(remainder), str(quotient), str(right)])
        source = (f'array[int[8],2] v={{{left},{right}}}; int i=0; int j=-1; '
                  'v[i]%=v[j];')
        check_program(bra, source, ('V1:0', 'V1:1'), [str(remainder), str(right)])

    check_program(bra, '''int[1] a=-1; int[8] b=-1; a/=b;
        int[8] c=-128; c/=b;''', ('A1', 'C1'), ['-1', '-128'])
    check_program(bra, '''array[int[8],2] v={-7,3}; int i=0; v[i]/=v[i];
        int[8] a=-7; a%=a;''', ('V1:0', 'V1:1', 'A1'), ['1', '3', '0'])
    check_program(bra, f'''array[int[{width}],1] v={{{minimum}}}; int i=0;
        v[i]%=-1; int[{width}] a={minimum}; a%=-1;''', ('V1:0', 'A1'), ['0', '0'])
    check_program(bra, '''array[int[8],2] v={-7,3}; int i=2; int[8] a=-7; int[8] z=0;
        if(false) {v[i]/=z; a%=z;} for int j in [1:0] {v[i]%=z;}''',
                  ('V1:0', 'V1:1', 'A1'), ['-7', '3', '-7'])
    for operator, diagnostic in (('/=', 'integer division by zero'),
                                 ('%=', 'integer remainder by zero')):
        for source in (f'int[8] a=1; int[8] z=0; a{operator}z;',
                       f'array[int[8],1] v={{1}}; int i=0; int[8] z=0; v[i]{operator}z;'):
            check_program(bra, source, (), [], diagnostic=diagnostic)
    for source in (f'int[{width}] a={minimum}; a/=-1;',
                   f'array[int[{width}],1] v={{{minimum}}}; int i=0; v[i]/=-1;'):
        check_program(bra, source, (), [], diagnostic='integer division overflow')
    for source in ('array[int[8],2] v={1,2}; int i=2; v[i]/=1;',
                   'array[int[8],2] v={1,2}; int i=0; int j=2; v[i]%=v[j];'):
        check_program(bra, source, (), [], diagnostic='assertion failed in ASSERT')
    print('Sized signed compound division and remainder numerical checks passed')


if __name__ == '__main__':
    main()
