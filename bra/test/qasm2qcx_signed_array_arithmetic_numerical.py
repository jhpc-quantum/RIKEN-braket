#!/usr/bin/env python3
"""Execute sized signed array arithmetic with bra (#794)."""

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

    for array_width, left, right in ((1, -1, 0), (8, 127, -128),
                                     (16, 100, -3), (width, -10, 2)):
        for operator, operation in (('+', lambda a, b: a+b),
                                    ('-', lambda a, b: a-b),
                                    ('*', lambda a, b: a*b)):
            source = (f'array[int[{array_width}],2] v={{{left},{right}}}; '
                      f'int i=0; int j=-1; int[8] a=1; '
                      f'int r=v[i] {operator} (v[j]+a); int[8] d=v[0] {operator} (v[-1]+a);')
            expected = operation(left, right+1)
            check_program(bra, source, ('R1', 'D1'), [str(expected), str(narrow(expected, 8))])

    check_program(bra, '''array[int[8],2] v={127,-128}; int i=0; int[8] a=1;
        a=(v[i]+a)*2;''', ('A1',), ['0'])
    check_program(bra, f'''array[int[8],2] v={{127,-128}}; int i=2; int[8] a=1;
        int[8] result=7; int b={maximum};
        if(false) {{ result=v[i]+a; result=v[0]+b; }}
        for int j in [1:0] {{ result=v[i]+a; }}''', ('RESULT63',), ['7'])
    check_program(bra, 'array[int[8],2] v={1,2}; int i=2; int[8] a=1; int r=v[i]+a;',
                  (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, f'array[int[8],2] v={{127,-128}}; int i=0; int b={maximum}; int r=v[i]+b;',
                  (), [], diagnostic='integer arithmetic overflow in LET')
    print('Sized signed array arithmetic numerical checks passed')


if __name__ == '__main__':
    main()
