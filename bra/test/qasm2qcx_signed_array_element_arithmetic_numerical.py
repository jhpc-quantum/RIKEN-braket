#!/usr/bin/env python3
"""Execute signed arithmetic assignments to array elements with bra (#800)."""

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

    for target_width, array_width, left, right in ((1, 8, -1, 1), (8, 8, 127, -1),
                                                    (16, 8, 100, -3), (8, width, -10, 2),
                                                    (width, 8, -10, 2)):
        for operator, operation in (('+', lambda a, b: a+b),
                                    ('-', lambda a, b: a-b),
                                    ('*', lambda a, b: a*b)):
            source = (f'array[int[{target_width}],2] v={{0,0}}; '
                      f'array[int[{array_width}],2] w={{{left},{right}}}; '
                      f'int i=0; int j=-1; int[8] a=1; '
                      f'v[i]=w[0] {operator} (w[j]+a);')
            check_program(bra, source, ('V1:0', 'V1:1'),
                          [str(narrow(operation(left, right+1), target_width)), '0'])

    check_program(bra, '''array[int[8],2] v={127,-128}; int i=0; int j=1; int[8] a=1;
        v[i]=v[i]+a; v[j]=(v[i]+a)*2;''', ('V1:0', 'V1:1'), ['-128', '2'])
    check_program(bra, '''array[int[8],2] v={1,2}; int i=-1; int j=0;
        v[i]=v[j]+v[i];''', ('V1:0', 'V1:1'), ['1', '3'])
    check_program(bra, f'''array[int[8],2] v={{1,2}}; int i=2; int b={maximum};
        if(false) {{v[i]=v[0]+1; v[0]=v[0]+b;}}
        for int j in [1:0] {{v[i]=v[0]+1;}}''', ('V1:0', 'V1:1'), ['1', '2'])
    for source in ('array[int[8],2] v={1,2}; int i=2; v[i]=v[0]+1;',
                   'array[int[8],2] v={1,2}; int i=0; int j=2; v[i]=v[j]+1;'):
        check_program(bra, source, (), [], diagnostic='assertion failed in ASSERT')
    for operand, value, expression in (('1', maximum, 'v[0]+b'),
                                        ('-1', minimum, 'v[0]+b'),
                                        ('2', maximum, 'v[0]*b')):
        source = f'array[int[8],1] v={{{operand}}}; int i=0; int b={value}; v[i]={expression};'
        check_program(bra, source, (), [], diagnostic='integer arithmetic overflow in LET')
    print('Sized signed array-element arithmetic assignment numerical checks passed')


if __name__ == '__main__':
    main()
