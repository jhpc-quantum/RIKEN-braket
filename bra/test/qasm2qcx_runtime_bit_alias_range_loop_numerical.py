#!/usr/bin/env python3
"""Execute the direct-register baseline for runtime bit-alias range loops."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for declaration in ('bit[4] bits="1010";', 'const bit[4] bits="1010";'):
        check_program(bra, declaration + ''' int first=-4; int last=3; int visits=0; int total=0;
            for bit b in bits[first:last] {visits+=1; if(b) {total+=1;}}''',
            ('VISITS63', 'TOTAL31'), ['8', '4'])
        check_program(bra, declaration + ''' int first=0; int step=3; int last=4; int total=0;
            for bit b in bits[first:step:last] {if(b) {total+=1;}}''', ('TOTAL31',), ['1'])
        check_program(bra, declaration + ''' int first=0; int step=0; int last=3;
            for bit b in bits[first:step:last] {break;}''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[1] bits="1"; int first=-1; int last=0; int visits=0; int total=0;
        for bit b in bits[first:last] {visits+=1; if(b) {total+=1;} bits[0]=0;}''',
        ('VISITS63', 'TOTAL31'), ['2', '1'])
    check_program(bra, '''bit[4] bits="1010"; int zero=0; int total=0;
        if(false) {for bit b in bits[1/zero:0:3] {total+=1;}}''', ('TOTAL31',), ['0'])
    print('Runtime bit-range loop baseline checks passed')


if __name__ == '__main__':
    main()
