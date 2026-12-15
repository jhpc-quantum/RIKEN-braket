#!/usr/bin/env python3
"""Execute sized signed unary negation with bra (#810)."""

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
    minimum = qasm2qcx.QASM2QCXConverter.QCX_INT_MIN

    for source_width, value in ((1, -1), (8, -128), (8, 127), (16, -100), (width, -10)):
        source = (f'const int[{source_width}] A={value}; const int C=-A; '
                  f'int[{source_width}] a={value}; int r=-a; int[8] n=-a; int c=C;')
        check_program(bra, source, ('R1', 'N1', 'C1'),
                      [str(-value), str(narrow(-value, 8)), str(-value)])

    check_program(bra, '''array[int[8],2] v={-128,3}; int i=0; int j=-1;
        int[8] a=-128; int x=-v[i]; int y=-(v[i]+v[j]);
        int[8] n=-a; a+=-v[j]; v[j]=-v[i]+(-a);''',
                  ('X1', 'Y1', 'N1', 'A1', 'V1:1'), ['128', '125', '-128', '125', '3'])
    check_program(bra, f'''int[{width}] a={minimum}; int r=7;
        if(false) {{r=-a;}} bool safe=true || (-a>0);''', ('R1', 'SAFE15'), ['7', '1'])
    for source in (f'int[{width}] a={minimum}; int r=-a;',
                   f'array[int[{width}],1] v={{{minimum}}}; int i=0; int r=-v[i];'):
        check_program(bra, source, (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, 'array[int[8],1] v={1}; int i=2; int r=-v[i];',
                  (), [], diagnostic='assertion failed in ASSERT')
    print('Sized signed unary negation numerical checks passed')


if __name__ == '__main__':
    main()
