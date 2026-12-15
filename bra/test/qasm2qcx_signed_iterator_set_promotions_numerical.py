#!/usr/bin/env python3
"""Execute supported signed iterator set promotions through bra (#824)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''int[16] wide=130; int raw=4; uint[7] u=5; int total=0;
        for int[8] i in {int[8](wide+0),1+2,raw,u} {total+=i;}''',
        ('TOTAL31',), ['-114'])
    check_program(bra, '''int raw=128; int total=0;
        for int[8] i in {raw} {total+=i;}''',
        (), [], diagnostic='assertion failed in ASSERT')
    print('Signed iterator set promotion numerical checks passed')


if __name__ == '__main__':
    main()
