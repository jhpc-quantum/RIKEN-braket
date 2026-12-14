#!/usr/bin/env python3
"""Execute sized signed scalar compound arithmetic with bra (#792)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def narrow(value, width):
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

    for target_width, left, right in ((1, -1, 1), (8, 127, 1),
                                      (8, -128, -1), (16, 100, -3),
                                      (width, -10, 2)):
        for operator, operation in (('+=', lambda a, b: a + b),
                                    ('-=', lambda a, b: a - b),
                                    ('*=', lambda a, b: a * b)):
            source = (f'int[{target_width}] a={left}; const int[8] B={right}; '
                      f'int[8] b={right}; a {operator} b+B;')
            check_program(bra, source, ('A1',),
                          [str(narrow(operation(left, right + right), target_width))])

    check_program(bra, 'int[8] a=100; a += a*2;', ('A1',), ['44'])
    check_program(bra, 'int[8] a=-128; a -= a;', ('A1',), ['0'])
    check_program(bra, 'int[8] a=12; a *= a;', ('A1',), ['-112'])
    check_program(bra, f'''int[8] a=2; int b={maximum};
        if(false) {{ a *= b; }} for int i in [1:0] {{ a += b; }}''', ('A1',), ['2'])
    check_program(bra, '''int[8] a=0; int last=3;
        for int i in [1:last] { a+=2; }''', ('A1',), ['6'])
    for source in (f'int[8] a=1; int b={maximum}; a+=b;',
                   f'int[8] a=-2; int b={maximum}; a-=b;',
                   f'int[8] a=2; int b={maximum}; a*=b;',
                   f'int[8] a=1; int b={minimum}; a+=b-1;'):
        check_program(bra, source, (), [], diagnostic='integer arithmetic overflow in LET')
    print('Sized signed scalar compound arithmetic numerical checks passed')


if __name__ == '__main__':
    main()
