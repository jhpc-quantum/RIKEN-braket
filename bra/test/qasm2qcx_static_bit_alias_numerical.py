#!/usr/bin/env python3
"""Execute static bit-alias reads, writes and iteration through bra."""

import argparse
import pathlib

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', type=pathlib.Path, required=True)
    bra = parser.parse_args().bra
    check_program(bra, '''bit[4] bits = "0000";
        let selected = bits[{2, 0, 2}]; bits[2] = 1;
        bit[3] result; result = selected;''',
        ('RESULT63:0', 'RESULT63:1', 'RESULT63:2'), ['1', '0', '1'])
    check_program(bra, '''const bit[4] bits = "1010";
        let selected = bits[1:3]; bit result; result = selected[0];''',
        ('RESULT63',), ['1'])
    check_program(bra, '''bit[4] bits = "0101";
        let selected = bits[1:2]; selected = bits[0:1];''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['1', '1', '0', '0'])
    check_program(bra, '''bit[4] bits = "0100"; let selected = bits[{2, 0, 2}];
        int total = 0; for bit value in selected {
            total *= 2; if (value) {total += 1;}
        }''', ('TOTAL31',), ['5'])
    check_program(bra, '''bit[4] bits = "0100"; let selected = bits[{2, 0}];
        int total = 0; for bit value in selected {
            total *= 2; if (value) {total += 1; bits[0] = 1;}
        }''', ('TOTAL31',), ['3'])
    check_program(bra, '''bit[4] bits = "0000"; let selected = bits[1:2];
        selected[0] = 1; selected ^= "10";''',
        ('BITS15:1', 'BITS15:2'), ['1', '1'])
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; x q[0];
        bit[4] bits = "0000"; let selected = bits[{3, 1}];
        selected = measure q[0:1];''', ('BITS15:3', 'BITS15:1'), ['1', '0'])
    print('Static bit alias numerical checks passed')


if __name__ == '__main__':
    main()
