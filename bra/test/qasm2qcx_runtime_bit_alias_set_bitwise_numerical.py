#!/usr/bin/env python3
"""Check the direct-register baseline for runtime alias-set bitwise assignments."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for operator, expected in (('&=', ['0', '0']), ('|=', ['1', '1']), ('^=', ['1', '1'])):
        check_program(bra, f'''bit[4] bits="1000"; int i=0; int j=3;
            bits[{{i,j}}] {operator} bits[{{j,i}}];''', ('BITS15:0', 'BITS15:3'), expected)
        check_program(bra, f'''bit[4] bits="1000"; int i=3; int j=-1; int zero=0;
            bits[{{i,j}}] {operator} bits[{{1/zero,0}}];''', (), [],
            diagnostic='assertion failed in ASSERT')
        check_program(bra, f'''bit[4] bits="1010"; int zero=0;
            if(false) {{bits[{{1/zero,0}}] {operator} bits[{{1/zero,0}}];}}''',
            ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['0', '1', '0', '1'])
    print('Runtime bit-set bitwise assignment baseline checks passed')


if __name__ == '__main__':
    main()
