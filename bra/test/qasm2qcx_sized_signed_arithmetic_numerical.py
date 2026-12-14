#!/usr/bin/env python3
"""Check initial sized signed scalar arithmetic with bra (#790)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def signed_narrow(value, width):
    bits = value % (1 << width)
    return bits if bits < (1 << (width - 1)) else bits - (1 << width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    width = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    maximum = qasm2qcx.QASM2QCXConverter.QCX_INT_MAX
    minimum = qasm2qcx.QASM2QCXConverter.QCX_INT_MIN

    for left_width, right_width, left, right in ((1, 8, -1, 1), (8, 16, 127, -1),
                                                  (8, 8, -128, -1), (16, 8, 100, 3),
                                                  (width, 8, -10, 2)):
        for operator, operation in (('+', lambda a, b: a+b),
                                    ('-', lambda a, b: a-b),
                                    ('*', lambda a, b: a*b)):
            expected = operation(left, right)
            source = f'''const int[{left_width}] A={left}; const int[{right_width}] B={right};
                const int K=A {operator} B;
                int[{left_width}] a={left}; int[{right_width}] b={right};
                int r=a {operator} b; int[8] d=a {operator} b; int c=K;'''
            check_program(bra, source, ('R1', 'D1', 'C1', 'A1', 'B1'),
                          [str(expected), str(signed_narrow(expected, 8)),
                           str(expected), str(left), str(right)])

    check_program(bra, '''int[8] a=127; int[8] b=-1; int r=(a+a)*2; a=a+b;''',
                  ('R1', 'A1'), ['508', '126'])
    check_program(bra, f'''int[8] a=1; int[{width}] b={maximum}; int[8] target=9;
        if(false) {{ target=a+b; }} bool safe=true || (a+b>0);''',
                  ('TARGET63', 'SAFE15'), ['9', '1'])
    for source in (f'int[8] a=1; int[{width}] b={maximum}; int r=a+b;',
                   f'int[8] a=-1; int[{width}] b={minimum}; int r=b+a;',
                   f'int[8] a=2; int[{width}] b={maximum}; int r=a*b;'):
        check_program(bra, source, (), [], diagnostic='integer arithmetic overflow in LET')
    print('Sized signed scalar arithmetic numerical checks passed')


if __name__ == '__main__':
    main()
