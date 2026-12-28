#!/usr/bin/env python3
"""Check measurements into runtime ranges through bit aliases."""

import argparse
import pathlib
import resource
import subprocess

from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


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
    for first, step, last in ((2, -1, 1), (-3, 1, -2), (0, 2, 2)):
        expected = ['0'] * 4
        for alias_index, outcome in zip(range(first, last + (1 if step > 0 else -1), step), (1, 0)):
            expected[(3, 1, 0)[alias_index % 3]] = str(outcome)
        check_program(bra, f'''include "stdgates.inc"; qubit[3] q; x q[1]; bit[4] flags="0000";
            let a=flags[{{3,1,0}}]; int first={first}; int step={step}; int last={last};
            a[first:step:last]=measure q[{{1,0}}];''', outputs, expected)
    for first, step, last in ((0, 0, 1), (0, 1, 3), (2, 1, 0)):
        check_program(bra, f'''qubit[3] q; bit[4] flags="0000"; let a=flags[{{3,1,0}}];
            int first={first}; int step={step}; int last={last};
            a[first:step:last]=measure q[{{0,1}}];''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''include "stdgates.inc"; qubit[2] q; x q[0]; x q[1]; bit[4] flags="0000";
        let a=flags[{3,1,0}]; let b=a[{2,0}]; int first=0; int last=1;
        b[first:last]=measure q;''', outputs, ['1', '0', '0', '1'])
    check_program(bra, '''include "stdgates.inc"; qubit[2] q; x q[0]; bit[4] flags="0000";
        bit[2] other="11"; let a=flags[{3,0}]; int first=0; int last=0;
        {let flags=other[0:1]; a[first:last]=measure q[{0}];}''',
        outputs + ('OTHER31:0', 'OTHER31:1'), ['0', '0', '0', '1', '1', '1'])
    check_program(bra, '''include "stdgates.inc"; qubit[2] q; x q[0]; bit[4] flags="0000"; int last=1;
        for int i in [0:last] {let a=flags[{3,1}]; a[i:i]=measure q[{0}];}''',
        outputs, ['0', '1', '0', '1'])
    check_program(bra, '''include "stdgates.inc"; qubit[2] q; x q[0]; bit[1] flags="0";
        let a=flags; int first=-1; a[first:first]=measure q[{0}];''', ('FLAGS31',), ['1'])
    check_program(bra, '''include "stdgates.inc"; qubit[2] q; x q[0]; bit[4] flags="1000";
        let a=flags[{3,0}]; int last=1; a[int(flags[3]):last]=measure q[{0}];''',
        outputs, ['1', '0', '0', '1'])
    check_program(bra, '''include "stdgates.inc"; qubit[2] q; h q[0]; bit[4] flags="1010";
        let a=flags[{3,0}]; int zero=0; if(false) {a[1/zero:0]=measure q;}
        h q[0]; bit[2] result=measure q;''',
        outputs + ('RESULT63:0',), ['0', '1', '0', '1', '0'])
    check_program(bra, '''include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0],q[1];
        bit[4] flags="0000"; let a=flags[{3,0}]; int first=0; int last=1;
        a[first:last]=measure q; bit[2] repeat=measure q;
        bool same=flags[3]==flags[0]; bool stable=(flags[3]==repeat[0]) && (flags[0]==repeat[1]);''',
        ('SAME15', 'STABLE63'), ['1', '1'])
    # Invalid destinations must fail before the first measurement collapses q.
    for selection, bounds in (('{3,1,3}', 'first:2:last'), ('{3,1,0}', 'first:last')):
        program = f'''OPENQASM 3.0; qubit[2] q; bit[4] flags="1010"; let a=flags[{selection}];
            int first=0; int last=2; a[{bounds}]=measure q;'''
        lines = qasm2qcx.convert(program)
        instrumented = []
        marker_count = 0
        for line in lines:
            if line.startswith('M '):
                instrumented.append('PRINTLN 777')
                marker_count += 1
            instrumented.append(line)
        assert marker_count == 2
        result = subprocess.run([str(bra)], input='\n'.join(instrumented) + '\n',
                                text=True, capture_output=True, timeout=30)
        assert result.returncode != 0 and 'assertion failed in ASSERT' in result.stderr
        assert '777' not in result.stdout.split()
    try:
        qasm2qcx.convert('OPENQASM 3.0; qubit[2] q; const bit[2] flags="10"; let a=flags[0:1];'
                         ' int first=0; int last=1; a[first:last]=measure q;')
    except qasm2qcx.InvalidBitOperandException:
        pass
    else:
        raise AssertionError('Measurement through a constant alias must be rejected')
    for statement in ('a[first:last]=measure q[0];', 'measure q[0] -> a[first:last];'):
        try:
            qasm2qcx.convert('OPENQASM 3.0; qubit[2] q; bit[2] flags; let a=flags[0:1];'
                             ' int first=0; int last=0; ' + statement)
        except qasm2qcx.InvalidBitOperandException:
            pass
        else:
            raise AssertionError('A register destination must reject a scalar measurement source')
    print('Runtime alias-range measurement checks passed')


if __name__ == '__main__':
    main()
