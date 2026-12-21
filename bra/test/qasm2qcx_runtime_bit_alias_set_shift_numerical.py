#!/usr/bin/env python3
"""Execute the direct-register baseline for runtime alias-set shift assignments."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for operator in ('<<=', '>>='):
        for distance in (0, 1, 2, 3):
            selected = 2  # bits[{0,3}] from "1000", least-significant entry first.
            expected = ((selected << distance) & 3 if operator == '<<='
                        else selected >> distance)
            check_program(bra, f'''bit[4] bits="1000"; int i=0; int j=3; uint count={distance};
                bits[{{i,j}}] {operator} count;''', ('BITS15:0', 'BITS15:3'),
                [str(expected & 1), str((expected >> 1) & 1)])
        check_program(bra, f'''bit[4] bits="1000"; int i=3; int j=-1; int zero=0;
            bits[{{i,j}}] {operator} 1/zero;''', (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, f'''bit[4] bits="1000"; int i=0; int j=3; int count=-1;
            bits[{{i,j}}] {operator} count;''', (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, f'''bit[4] bits="1000"; int zero=0;
            if(false) {{bits[{{1/zero,0}}] {operator} 1/zero;}}''',
            ('BITS15:0', 'BITS15:3'), ['0', '1'])
    print('Runtime bit-set shift assignment baseline checks passed')


if __name__ == '__main__':
    main()
