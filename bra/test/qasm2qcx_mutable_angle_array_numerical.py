#!/usr/bin/env python3
"""Execute mutable angle array iterator assignments through bra (#836)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")}; angle[4] total=0.0;
        for angle[4] value in a {total+=value; value=angle[4]("0011"); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['9', '1', '2'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")}; angle[8] total=0.0;
        for angle[8] value in a {value=angle[4]("0011"); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['96', '1', '2'])
    check_program(bra, '''array[angle[4],1] a={0.0}; angle[8] wide=angle[8]("10100101"); angle[4] total=0.0;
        for angle[4] value in a {value=wide; total+=value;}''', ('TOTAL31',), ['10'])
    check_program(bra, '''array[angle[4],3] a={angle[4]("0001"),angle[4]("0010"),angle[4]("0011")};
        int first=1; angle[4] total=0.0;
        for angle[4] value in a[first:2] {total+=value; value=angle[4]("0101"); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1', 'A1:2'), ['15', '1', '2', '3'])
    check_program(bra, '''int[8] value=7; array[angle[4],1] a={0.0}; angle[4] total=0.0;
        for angle[4] value in a {value=pi/2; value=value; total+=value;}''',
        ('TOTAL31', 'VALUE31'), ['4', '7'])
    print('Mutable angle array iterator numerical checks passed')


if __name__ == '__main__':
    main()
