#!/usr/bin/env python3
"""Execute mutable expanded signed for iterators through bra (#826)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''int i=7; int total=0;
        for int i in [0:2] {total+=i; i=10; total+=i;}''',
        ('I1', 'TOTAL31'), ['7', '33'])
    check_program(bra, '''int total=0;
        for int[8] i in {0,1} {i+=127; i+=1; total+=i;}''',
        ('TOTAL31',), ['-255'])
    check_program(bra, '''int total=0;
        for int i in [0:2] {i=i+1; total+=i; continue;}''',
        ('TOTAL31',), ['6'])
    print('Mutable expanded iterator numerical checks passed')


if __name__ == '__main__':
    main()
