#!/usr/bin/env python3
"""Check runtime scalar reads from constant bit registers with bra (#786)."""

import argparse
import pathlib
import resource

from qasm2qcx_integer_array_numerical import check_error
from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for width, pattern in ((1, 1), (4, 0b1010), (32, 0x80000001),
                           (33, (1 << 32) | 1), (65, (1 << 64) | (1 << 32) | 1)):
        for position in sorted({0, width // 2, width - 1}):
            for typename, index in (('int', position), ('int', position - width), ('uint', position)):
                bit = (pattern >> position) & 1
                source = f'''const bit[{width}] FLAGS="{pattern:0{width}b}";
                    {typename} i={index}; bit out=FLAGS[i]; bool ready=FLAGS[i];
                    int total=int(FLAGS[i]);'''
                check_program(bra, source, ('OUT7', 'READY31', 'TOTAL31'), [str(bit)] * 3)

    check_program(bra, '''const bit[4] FLAGS="1010"; int i=-1; bit out=0; int total=0;
        { const bit[4] FLAGS=~FLAGS; out=FLAGS[i]; }
        for int j in [0:3] { total+=int(FLAGS[j]); }
        while(i<0) { total+=int(FLAGS[i]); i+=1; }''',
                  ('OUT7', 'TOTAL31', 'I1'), ['0', '3', '0'])
    check_program(bra, '''const bit[4] FLAGS="1010"; int bad=4; bit out=0;
        bool ready=false && FLAGS[bad]; if(false) { out=FLAGS[bad]; }
        out=true || FLAGS[bad];''', ('OUT7', 'READY31'), ['1', '0'])
    for index in (-5, 4, qasm2qcx.QASM2QCXConverter.QCX_INT_MIN,
                  qasm2qcx.QASM2QCXConverter.QCX_INT_MAX):
        check_error(bra, f'const bit[4] FLAGS="1010"; int i={index}; bit out=FLAGS[i];',
                    'assertion failed in ASSERT')
    check_error(bra, 'const bit[4] FLAGS="1010"; int zero=0; bit out=FLAGS[1/zero];',
                'integer division by zero in LET')
    maximum_uint = (1 << qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH) - 1
    check_error(bra, f'const bit[4] FLAGS="1010"; uint i={maximum_uint}; bit out=FLAGS[i];',
                'UINT to INT conversion out of range')
    print('Runtime constant bit-index numerical checks passed')


if __name__ == '__main__':
    main()
