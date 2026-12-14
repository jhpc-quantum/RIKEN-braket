#!/usr/bin/env python3
"""Check scalar comparison operand execution order with bra (#806)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    prefix = 'array[int,1] v={1}; int i=2; int z=0; '
    for left, right, diagnostic in (('(1/z)', 'v[i]', 'integer division by zero'),
                                    ('v[i]', '(1/z)', 'assertion failed in ASSERT')):
        for operator in ('<', '<=', '>', '>=', '==', '!='):
            condition = f'{left}{operator}{right}'
            for body in (f'bool x={condition};', f'if({condition}) {{}}',
                         f'while({condition}) {{break;}}'):
                check_program(bra, prefix + body, (), [], diagnostic=diagnostic)

    check_program(bra, '''array[int,2] v={4,7}; int i=0; int j=1;
        bool a=(v[i]+1)<(v[j]-1); bool b=(v[i]+1)>(v[j]-1);
        bool c=(v[i]+1)==(v[j]-2);''', ('A1', 'B1', 'C1'), ['1', '0', '1'])
    check_program(bra, prefix + '''int r=7; if(false) {if((1/z)<v[i]) {r=1;}}
        bool x=false && ((1/z)<v[i]); bool y=true || ((1/z)<v[i]);''',
                  ('R1', 'X1', 'Y1'), ['7', '0', '1'])
    maximum = qasm2qcx.QASM2QCXConverter.QCX_UINT_MAX
    check_program(bra, f'uint u={maximum}; int z=0; bool b=int(u)<(1/z);',
                  (), [], diagnostic='UINT to INT conversion out of range')
    check_program(bra, f'uint u={maximum}; int z=0; bool b=(1/z)<int(u);',
                  (), [], diagnostic='integer division by zero')
    angle_prefix = 'array[int,1] v={1}; int i=2; uint[8] z=0; angle[8] a=pi; '
    check_program(bra, angle_prefix + 'bool b=(a/z)<(a/uint[8](v[i]));',
                  (), [], diagnostic='integer division by zero')
    check_program(bra, angle_prefix + 'bool b=(a/uint[8](v[i]))<(a/z);',
                  (), [], diagnostic='assertion failed in ASSERT')
    register_prefix = 'bit[4] b="1010"; int i=5; int z=0; '
    check_program(bra, register_prefix + 'bool r=b[1/z:1]==b[i:3];',
                  (), [], diagnostic='integer division by zero')
    check_program(bra, register_prefix + 'bool r=b[i:3]==b[1/z:1];',
                  (), [], diagnostic='assertion failed in ASSERT')
    print('Scalar comparison evaluation-order numerical checks passed')


if __name__ == '__main__':
    main()
