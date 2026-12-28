#!/usr/bin/env python3
"""Check shift compounds on runtime ranges through bit aliases."""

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
    outputs = ('BITS15:0', 'BITS15:3')
    for operator in ('<<=', '>>='):
        for initial in (0, 1, 8, 9):
            old = ((initial >> 3) & 1) | ((initial & 1) << 1)
            for distance in (0, 1, 2, 3):
                result = ((old << distance) & 3 if operator == '<<=' else old >> distance)
                check_program(bra, f'''bit[4] bits="{initial:04b}"; let a=bits[{{3,0}}];
                    int first=0; int last=1; uint n={distance}; a[first:last] {operator} n;''',
                    outputs, [str((result >> 1) & 1), str(result & 1)])
        check_program(bra, f'''bit[4] bits="1000"; let a=bits[{{3,0,3}}];
            int first=0; int last=2; int zero=0; a[first:2:last] {operator} 1/zero;''',
            (), [], diagnostic='assertion failed in ASSERT')
        for count_type, count in (('int', -1), ('uint', qasm2qcx.QASM2QCXConverter.QCX_UINT_MAX)):
            program = f'''bit[4] bits="1000"; let a=bits[{{3,0}}];
                int first=0; int last=1; {count_type} n={count}; a[first:last] {operator} n;'''
            if count < 0:
                check_program(bra, program, (), [], diagnostic='assertion failed in ASSERT')
            else:
                check_program(bra, program, outputs, ['0', '0'])
        for first, step, last in ((2, -1, 1), (-3, 1, -2), (0, 2, 2)):
            original = [0, 1, 0, 1]
            indices = [(3, 0, 1)[i % 3] for i in range(first, last + (1 if step > 0 else -1), step)]
            old = sum(original[position] << i for i, position in enumerate(indices))
            result = ((old << 1) & 3) if operator == '<<=' else (old >> 1)
            expected = original.copy()
            for offset, position in enumerate(indices):
                expected[position] = (result >> offset) & 1
            check_program(bra, f'''bit[4] bits="1010"; let a=bits[{{3,0,1}}];
                int first={first}; int step={step}; int last={last};
                a[first:step:last] {operator} 1;''',
                tuple(f'BITS15:{i}' for i in range(4)), [str(bit) for bit in expected])
        for first, step, last in ((0, 0, 1), (0, 1, 3), (2, 1, 0)):
            check_program(bra, f'''bit[4] bits="1010"; let a=bits[{{3,0,1}}];
                int first={first}; int step={step}; int last={last};
                a[first:step:last] {operator} 1;''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int first=0; int last=1;
        a[first:last] <<= int(a[first]);''', outputs, ['1', '0'])
    check_program(bra, '''bit[1] bits="1"; let a=bits; int i=-1; a[i:i] >>= 1;''', ('BITS15',), ['0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,1,0}]; let b=a[{2,0}];
        int first=0; int last=1; b[first:last] >>= 1;''', outputs, ['1', '0'])
    check_program(bra, '''bit[4] bits="1000"; bit[2] other="11"; let a=bits[{3,0}];
        int first=0; int last=1; {let bits=other[0:1]; a[first:last] <<= 1;}''',
        outputs + ('OTHER31:0', 'OTHER31:1'), ['1', '0', '1', '1'])
    check_program(bra, '''bit[4] bits="1000"; int last=1;
        for int i in [0:last] {let a=bits[{3,0}]; a[i:i] <<= 1;}''', outputs, ['0', '0'])
    check_program(bra, '''bit[4] bits="1111"; let a=bits[1:2]; int zero=0;
        if(false) {a[1/zero:0] <<= 1/zero;}''', outputs, ['1', '1'])
    # Mapped duplicates and negative counts must fail before the first store.
    for selection, count in (('{3,0,3}', '1'), ('{3,0,1}', '-1')):
        program = f'''OPENQASM 3.0; bit[4] bits="1111"; let a=bits[{selection}];
            int first=0; int last=2; a[first:2:last] <<= {count};'''
        lines = qasm2qcx.convert(program)
        instrumented = []
        marker_count = 0
        for line in lines:
            if line.startswith('LET BITS15:QASM2QCX_'):
                instrumented.append('PRINTLN 777')
                marker_count += 1
            instrumented.append(line)
        assert marker_count == 1
        result = subprocess.run([str(bra)], input='\n'.join(instrumented) + '\n',
                                text=True, capture_output=True, timeout=30)
        assert result.returncode != 0 and 'assertion failed in ASSERT' in result.stderr
        assert '777' not in result.stdout.split()
    try:
        qasm2qcx.convert('OPENQASM 3.0; const bit[2] bits="10"; let a=bits[0:1];'
                         ' int first=0; int last=1; a[first:last] <<= 1;')
    except qasm2qcx.InvalidBitOperandException:
        pass
    else:
        raise AssertionError('Assignment through a constant alias must be rejected')
    print('Runtime alias-range shift checks passed')


if __name__ == '__main__':
    main()
