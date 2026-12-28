#!/usr/bin/env python3
"""Check measurements into runtime ranges through bit aliases."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    outputs = tuple(f'FLAGS31:{i}' for i in range(4))
    for statement in ('a[first:last]=measure q[{1,0}];',
                      'measure q[{1,0}] -> a[first:last];'):
        check_program(bra, '''include "stdgates.inc"; qubit[3] q; x q[1];
            bit[4] flags="0101"; let a=flags[{3,1,0}]; int first=0; int last=1; ''' + statement,
            outputs, ['1', '0', '1', '1'])
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; x q[1]; bit[4] flags="0000";
        let a=flags[{3,0}]; int first=0; int last=1; a[first:last]=measure q[{1,1}];''',
        outputs, ['1', '0', '0', '1'])
    check_program(bra, '''qubit[3] q; bit[4] flags="1010"; let a=flags[{3,1,3}];
        int first=0; int last=2; a[first:2:last]=measure q[{0,1}];''',
        (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''qubit[3] q; bit[4] flags="1010"; let a=flags[{3,1,0}];
        int first=0; int last=2; a[first:last]=measure q[{0,1}];''',
        (), [], diagnostic='assertion failed in ASSERT')
    print('Runtime alias-range measurement checks passed')


if __name__ == '__main__':
    main()
