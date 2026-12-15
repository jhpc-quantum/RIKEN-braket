#!/usr/bin/env python3
"""Execute casts of signed-array arithmetic through bra (#818)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def narrow(value, width):
    bits = value % (1 << width)
    return bits - (1 << width) if bits >= 1 << (width - 1) else bits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''array[int[8],2] a={127,-128}; int i=0; int j=-1;
        int r=int[8](a[i]+1)+1; int n=int[16](int[8](a[i]+1));
        array[int[8],2] b={int[8](a[i]+1),int[8](-a[j])};
        a[i]=int[8](a[i]+1);''',
        ('R1', 'N1', 'B1:0', 'B1:1', 'A1:0'), ['-127', '-128', '-128', '-128', '-128'])
    check_program(bra, 'array[int[8],1] a={1}; int i=2; int x=int[8](a[i]+1);',
                  (), [], diagnostic='assertion failed in ASSERT')
    native = qasm2qcx.QASM2QCXConverter.QCX_INT_MAX.bit_length() + 1
    for cast_width in (1, 8, native):
        for destination_width in (1, 8, native):
            result = narrow(narrow(127 + 1, cast_width) + 1, destination_width)
            source = (f'array[int[8],1] a={{127}}; int i=0; '
                      f'array[int[{destination_width}],1] b={{int[{cast_width}](a[i]+1)+1}};')
            check_program(bra, source, ('B1:0',), [str(result)])
    prefix = 'array[int[8],1] a={1}; int i=2; int z=0; '
    for operand, diagnostic in (('a[i]+1/z', 'assertion failed in ASSERT'),
                                ('1/z+a[i]', 'integer division by zero')):
        check_program(bra, prefix + f'int x=int[8]({operand});', (), [], diagnostic=diagnostic)
    maximum = qasm2qcx.QASM2QCXConverter.QCX_INT_MAX
    check_program(bra, f'array[int[{native}],1] a={{{maximum}}}; int x=int[8](a[0]+1);',
                  (), [], diagnostic='integer arithmetic overflow')
    check_program(bra, prefix + 'int x=7; if(false) {x=int[8](a[i]+1/z);} '
                  'bool b=true || (int[8](a[i]+1/z)>0);', ('X1', 'B1'), ['7', '1'])
    print('Casts of signed-array arithmetic numerical checks passed')


if __name__ == '__main__':
    main()
