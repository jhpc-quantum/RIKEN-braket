#!/usr/bin/env python3
"""Execute sized signed array-element compound arithmetic with bra (#798)."""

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
        for operator, operation in (('+=', lambda a, b: a+b),
                                    ('-=', lambda a, b: a-b),
                                    ('*=', lambda a, b: a*b)):
            source = (f'array[int[{target_width}],2] v={{{left},0}}; '
                      f'array[int[8],1] w={{{right}}}; int i=0; int j=-1; '
                      f'v[i] {operator} w[j];')
            check_program(bra, source, ('V1:0', 'V1:1'),
                          [str(narrow(operation(left, right), target_width)), '0'])

    check_program(bra, 'array[int[8],2] v={127,-128}; int i=0; v[i]+=v[i];',
                  ('V1:0', 'V1:1'), ['-2', '-128'])
    check_program(bra, 'array[int[8],2] v={3,4}; int i=-1; int j=0; v[i]*=v[j]+i;',
                  ('V1:0', 'V1:1'), ['3', '8'])
    check_program(bra, '''array[int[8],2] v={1,2}; int i=2; int j=0;
        if(false) { v[i]+=v[j]; } for int k in [1:0] { v[i]*=v[j]; }''',
                  ('V1:0', 'V1:1'), ['1', '2'])
    check_program(bra, 'array[int[8],2] v={1,2}; int i=2; v[i]+=1;',
                  (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, 'array[int[8],2] v={1,2}; int i=0; int j=2; v[i]+=v[j];',
                  (), [], diagnostic='assertion failed in ASSERT')
    for operator, left, rhs in (('+=', 1, maximum), ('-=', -2, maximum),
                                ('*=', 2, maximum), ('+=', -1, minimum)):
        source = f'array[int[8],1] v={{{left}}}; int i=0; int b={rhs}; v[i] {operator} b;'
        check_program(bra, source, (), [], diagnostic='integer arithmetic overflow in LET')
    print('Sized signed array-element compound numerical checks passed')


if __name__ == '__main__':
    main()
