#!/usr/bin/env python3
"""Execute static bit aliases declared in loop bodies through bra."""

import argparse
import pathlib

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', type=pathlib.Path, required=True)
    bra = parser.parse_args().bra
    outputs = ('BITS15:1', 'BITS15:2')
    for loop, increment, expected in (
            ('for int i in [0:2]', '', ['1', '1']),
            ('for int i in [0:last]', '', ['0', '0']),
            ('while (i<3)', 'i+=1;', ['1', '1'])):
        check_program(bra, '''bit[4] bits="0000"; int last=1; int i=0; ''' + loop + ''' {
            let a=bits[1:2]; a^="11"; ''' + increment + '}', outputs, expected)
    check_program(bra, '''bit[4] bits="0010"; int total=0;
        for int i in [0:0] {
            let a=bits[1:2]; for bit value in a {
                if (value) { total+=1; bits[2]=1; }
            }
        }''', ('TOTAL31',), ['2'])
    check_program(bra, '''bit[4] bits="0000";
        for int i in [0:1] {
            let a=bits[0:1]; { let a=bits[2:3]; a="11"; }
            let reversed=a[{1,0}]; reversed="11";
        }''', ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '1', '1', '1'])
    check_program(bra, '''int last=2; int total=0; for int i in [0:last] {
        bit[2] local="10"; let a=local; if (a[1]) {total+=1;}
    }''', ('TOTAL31',), ['3'])
    check_program(bra, '''bit[4] bits="0000"; int last=2;
        for int i in [0:last] {if (i==1) {continue;} let a=bits[1:2]; a^="11";}''',
        outputs, ['0', '0'])
    check_program(bra, '''bit[4] bits="0000"; int i=0;
        while (i<3) {let a=bits[1:2]; a^="11"; break;}''', outputs, ['1', '1'])
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; x q[0];
        bit[4] bits="0000"; int last=0;
        for int i in [0:last] {let a=bits[1:2]; a=measure q[0:1];}''',
        outputs, ['1', '0'])
    print('Loop-local static bit alias numerical checks passed')


if __name__ == '__main__':
    main()
