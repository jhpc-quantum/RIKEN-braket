#!/usr/bin/env python3
"""Execute signed array reads in scalar compound arithmetic with bra (#796)."""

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

    for target_width, array_width, left, first, last in (
            (1, 8, -1, 1, -1), (8, 8, 127, 1, -2),
            (16, 8, 100, -3, 2), (8, width, 2, -10, 3),
            (width, 8, -10, 2, -1)):
        for operator, operation in (('+=', lambda a, b: a+b),
                                    ('-=', lambda a, b: a-b),
                                    ('*=', lambda a, b: a*b)):
            source = (f'array[int[{array_width}],2] v={{{first},{last}}}; '
                      f'int i=0; int j=-1; int[{target_width}] a={left}; '
                      f'a {operator} v[i]+v[j];')
            check_program(bra, source, ('A1',),
                          [str(narrow(operation(left, first+last), target_width))])

    check_program(bra, '''array[int[8],2] v={127,-128}; int i=0; int j=1;
        int[8] a=2; a+=(v[i]+v[j])+a;''', ('A1',), ['3'])
    check_program(bra, 'array[int[8],2] v={5,7}; int[8] a=1; a+=v[a];', ('A1',), ['8'])
    check_program(bra, f'''array[int[{width}],2] v={{{maximum},1}}; int i=2; int[8] a=2;
        if(false) {{ a+=v[i]; a*=v[0]; }}
        for int j in [1:0] {{ a+=v[i]; }}''', ('A1',), ['2'])
    check_program(bra, 'array[int[8],2] v={1,2}; int i=2; int[8] a=1; a+=v[i];',
                  (), [], diagnostic='assertion failed in ASSERT')
    for operator, left, value in (('+=', 1, maximum), ('-=', -2, maximum),
                                  ('*=', 2, maximum), ('+=', -1, minimum)):
        source = f'array[int[{width}],1] v={{{value}}}; int i=0; int[8] a={left}; a {operator} v[i];'
        check_program(bra, source, (), [], diagnostic='integer arithmetic overflow in LET')
    print('Signed array compound RHS numerical checks passed')


if __name__ == '__main__':
    main()
