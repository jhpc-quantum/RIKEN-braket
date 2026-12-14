#!/usr/bin/env python3
"""Check built-in argument conversion order with bra (#808)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    maximum = qasm2qcx.QASM2QCXConverter.QCX_UINT_MAX
    prefix = (f'uint u={maximum}; int z=0; array[int,1] v={{1}}; int i=2; '
              f'array[uint,1] w={{{maximum}}}; int j=0; ')
    for first in ('u', 'w[j]', 'u+uint(0)', 'int(u)'):
        for second in ('1/z', 'v[i]', 'mod(1/z,1)'):
            source = prefix + f'int r=mod({first},{second});'
            check_program(bra, source, (), [], diagnostic='UINT to INT conversion out of range')
    check_program(bra, prefix + 'int r=mod(1/z,u);', (), [], diagnostic='integer division by zero')
    check_program(bra, prefix + 'int r=mod(v[i],u);', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, f'const uint U={maximum}; int z=0; int r=mod(U,1/z);',
                  (), [], diagnostic='UINT to INT conversion out of range')
    check_program(bra, prefix + '''bool a=false && (mod(u,1/z)>0);
        bool b=true || (mod(w[j],v[i])>0);''', ('A1', 'B1'), ['0', '1'])
    check_program(bra, '''uint u=7; int b=3; int r=mod(u,b);
        int s=mod(mod(u,b)+4,mod(8,b)+1);''', ('R1', 'S1'), ['1', '2'])
    check_program(bra, '''array[int,2] v={7,3}; int i=0; int j=1;
        v[i]=mod(v[i]+1,v[j]);''', ('V1:0', 'V1:1'), ['2', '3'])
    print('Built-in function argument conversion-order numerical checks passed')


if __name__ == '__main__':
    main()
