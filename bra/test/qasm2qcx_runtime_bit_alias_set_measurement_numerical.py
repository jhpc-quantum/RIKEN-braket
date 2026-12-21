#!/usr/bin/env python3
"""Execute measurements into runtime bit-alias index sets."""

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
    for statement in ('a[{i,j}]=measure q[{1,0}];', 'measure q[{1,0}] -> a[{i,j}];'):
        check_program(bra, '''include "stdgates.inc"; qubit[3] q; x q[1]; bit[4] flags="0101";
            let a=flags[{3,1,0}]; int i=-3; uint j=2; ''' + statement,
            ('FLAGS31:0', 'FLAGS31:1', 'FLAGS31:2', 'FLAGS31:3'), ['0', '0', '1', '1'])
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; x q[1]; bit[4] flags="0000";
        let a=flags[{3,0}]; int i=0; int j=1; a[{i,j}]=measure q[{1,1}];''',
        ('FLAGS31:0', 'FLAGS31:3'), ['1', '1'])
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; x q[1]; bit[4] flags="1000";
        let a=flags[{3,0}]; int i=0; a[{i,int(flags[3])}]=measure q[{0,1}];''',
        ('FLAGS31:0', 'FLAGS31:3'), ['1', '0'])
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; x q[0]; bit[1] flags="0";
        let a=flags; int i=-1; a[{i}]=measure q[{0}];''', ('FLAGS31',), ['1'])
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; bit[4] flags="1010";
        let a=flags[{3,1,3}]; int i=0; int j=2; a[{i,j}]=measure q[{0,1}];''',
        (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; bit[4] flags="1010";
        let a=flags[{3,1}]; int i=2; a[{i}]=measure q[{0}];''',
        (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; bit[4] flags="1010";
        let a=flags[{3,1}]; uint i=uint(-1); a[{i}]=measure q[{0}];''',
        (), [], diagnostic='UINT to INT conversion out of range')
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; h q[0]; bit[4] flags="1010";
        let a=flags[{3,0}]; int zero=0; if(false) {a[{1/zero,0}]=measure q[{0,1}];}
        h q[0]; bit[3] result=measure q;''',
        ('FLAGS31:0', 'FLAGS31:3', 'RESULT63:0'), ['0', '1', '0'])
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; x q[0]; bit[4] flags="0000";
        int last=1; for int i in [0:last] {let a=flags[{3,1}]; a[{i}]=measure q[{0}];}''',
        ('FLAGS31:1', 'FLAGS31:3'), ['1', '1'])
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; x q[0]; bit[4] flags="0000";
        let first=flags[{3,1,0}]; let a=first[{2,0}];
        for int flags in [0:0] {a[{flags}]=measure q[{0}];}''', ('FLAGS31:0', 'FLAGS31:3'), ['1', '0'])
    check_program(bra, '''include "stdgates.inc"; qubit[3] q; x q[0]; bit[4] flags="0000";
        bit[2] other="00"; let a=flags[{3,0}]; int i=0;
        {let flags=other[0:1]; a[{i}]=measure q[{0}];}''',
        ('FLAGS31:3', 'OTHER31:0', 'OTHER31:1'), ['1', '0', '0'])
    check_program(bra, '''include "stdgates.inc"; qubit[5] q; h q[0]; cx q[0],q[1];
        bit[4] flags="0000"; let a=flags[{3,0}]; int i=0; int j=1;
        a[{i,j}]=measure q[{0,1}]; bit[2] repeat=measure q[{0,1}];
        bool same=flags[3]==flags[0]; bool stable=(flags[3]==repeat[0]) && (flags[0]==repeat[1]);''',
        ('SAME15', 'STABLE63'), ['1', '1'])
    print('Runtime bit alias-set measurement numerical checks passed')


if __name__ == '__main__':
    main()
