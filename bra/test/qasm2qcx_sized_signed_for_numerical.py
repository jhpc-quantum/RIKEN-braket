#!/usr/bin/env python3
"""Execute constant sized signed for iterators through bra (#822)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''int i=7; int total=0; int count=0;
        for int[8] i in {-128,0,127} {total+=i; count+=1;}
        for int[8] j in [3:-1:0] {if(j==2) {continue;} total+=j;}
        for int[1] k in {-1,0} {total+=k;}
        for int[8] x in [5:3] {total+=x;}''',
        ('I1', 'TOTAL31', 'COUNT31'), ['7', '2', '3'])
    print('Constant sized signed iterator numerical checks passed')


if __name__ == '__main__':
    main()
