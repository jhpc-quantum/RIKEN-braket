#!/usr/bin/env python3
"""Execute the direct-register baseline for runtime alias-set measurements."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for statement in ('flags[{i,j}]=measure q[{1,0}];',
                      'measure q[{1,0}] -> flags[{i,j}];'):
        check_program(bra, '''include "stdgates.inc"; qubit[3] q; x q[1];
            bit[4] flags="0101"; int i=3; uint j=0; ''' + statement,
            ('FLAGS31:0', 'FLAGS31:1', 'FLAGS31:2', 'FLAGS31:3'), ['0', '0', '1', '1'])
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; bit[4] flags="1010";
        int i=3; int j=-1; measure q[{1,0}] -> flags[{i,j}];''',
        (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; h q[0]; bit[4] flags="1010";
        int zero=0; if(false) {measure q[{1,0}] -> flags[{1/zero,0}];}
        h q[0]; bit[3] result=measure q;''',
        ('FLAGS31:0', 'FLAGS31:1', 'FLAGS31:2', 'FLAGS31:3', 'RESULT63:0', 'RESULT63:1', 'RESULT63:2'),
        ['0', '1', '0', '1', '0', '0', '0'])
    print('Runtime bit-set measurement baseline checks passed')


if __name__ == '__main__':
    main()
