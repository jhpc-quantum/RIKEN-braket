#!/usr/bin/env python3
"""Execute static bit-alias reads through bra."""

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
    print('Static bit alias read numerical checks passed')


if __name__ == '__main__':
    main()
