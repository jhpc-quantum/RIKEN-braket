#!/usr/bin/env python3
"""Check computed runtime-expression bitwise compounds on bit-alias ranges."""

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
    outputs = tuple(f'BITS15:{i}' for i in range(4))
    for operator in ('&=', '|=', '^='):
        for pattern in range(16):
            original = [(pattern >> i) & 1 for i in range(4)]
            expected = original.copy()
            for destination, source in ((3, 0), (0, 3)):
                rhs = original[source] ^ 1
                expected[destination] = {'&=': original[destination] & rhs,
                                         '|=': original[destination] | rhs,
                                         '^=': original[destination] ^ rhs}[operator]
            check_program(bra, f'''bit[4] bits="{pattern:04b}"; let a=bits[{{3,0}}];
                int first=0; int last=1; int lo=0; int stride=3; int hi=3;
                a[first:last] {operator} ~bits[lo:stride:hi];''',
                outputs, [str(bit) for bit in expected])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,0,3}]; bit[4] src="1010";
        int first=0; int last=2; int lo=0; int hi=1; a[first:2:last] ^= ~src[lo:hi];''',
        (), [], diagnostic='assertion failed in ASSERT')
    for operator in ('&=', '|=', '^='):
        for start, step, stop in ((2, -1, 1), (-3, 1, -2), (0, 2, 2)):
            original = [0, 1, 0, 1]
            expected = original.copy()
            destinations = range(start, stop + (1 if step > 0 else -1), step)
            for alias_index, rhs in zip(destinations, (1, 0)):
                position = (3, 0, 1)[alias_index % 3]
                expected[position] = {'&=': original[position] & rhs,
                                      '|=': original[position] | rhs,
                                      '^=': original[position] ^ rhs}[operator]
            check_program(bra, f'''bit[4] bits="1010"; let a=bits[{{3,0,1}}];
                const bit[4] src="1010"; int first={start}; int step={step}; int last={stop};
                int lo=0; int hi=1; a[first:step:last] {operator} ~src[lo:hi];''',
                outputs, [str(bit) for bit in expected])
        original = [0, 1, 0, 1]
        expected = original.copy()
        for position in (3, 0):
            expected[position] = {'&=': original[position] & 1, '|=': original[position] | 1,
                                  '^=': original[position] ^ 1}[operator]
        check_program(bra, f'''bit[4] bits="1010"; let a=bits[{{3,0}}]; bit[4] src="1010";
            int first=0; int last=1; int lo=0; int hi=1; int other=2; int upper=3;
            a[first:last] {operator} ~(src[lo:hi] ^ bits[other:upper]);''',
            outputs, [str(bit) for bit in expected])
        for first, step, last in ((0, 0, 1), (0, 1, 3), (2, 1, 0)):
            check_program(bra, f'''bit[4] bits="1010"; let a=bits[{{3,0,1}}]; bit[4] src="1010";
                int first={first}; int step={step}; int last={last}; int lo=0; int hi=1;
                a[first:step:last] {operator} ~src[lo:hi];''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}]; let b=a[{2,0}];
        bit[4] src="1000"; int first=0; int last=1; int lo=2; int hi=3;
        b[first:last] |= ~src[lo:hi];''', outputs, ['0', '1', '0', '0'])
    check_program(bra, '''bit[4] bits="0000"; bit[2] other="11"; let a=bits[{3,0}];
        bit[4] src="1000"; int first=0; int last=1; int lo=2; int hi=3;
        {let bits=other[0:1]; a[first:last] |= ~src[lo:hi];}''',
        outputs + ('OTHER31:0', 'OTHER31:1'), ['0', '0', '0', '1', '1', '1'])
    check_program(bra, '''bit[4] bits="0000"; bit[2] src="00"; int last=1;
        for int i in [0:last] {let a=bits[{3,0}]; a[i:i] |= ~src[i:i];}''',
        outputs, ['1', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="1111"; let a=bits[1:2]; bit[2] src="10"; int zero=0;
        if(false) {a[1/zero:0] ^= ~src[1/zero:0];}''', outputs, ['1', '1', '1', '1'])
    # Invalid destinations and nested RHS length mismatches must not store.
    for selection, target, rhs in (('{3,0,3}', 'first:2:last', 'src[lo:hi] << (1/zero)'),
                                    ('{3,0,1}', 'first:1', 'src[lo:hi] ^ bits[lo:2]')):
        program = f'''OPENQASM 3.0; bit[4] bits="1111"; let a=bits[{selection}];
            bit[4] src="1010"; int first=0; int last=2; int lo=0; int hi=1; int zero=0;
            a[{target}] ^= {rhs};'''
        lines = qasm2qcx.convert(program)
        instrumented = []
        markers = 0
        for line in lines:
            if line.startswith('LET BITS15:QASM2QCX_'):
                instrumented.append('PRINTLN 777')
                markers += 1
            instrumented.append(line)
        assert markers == 1
        result = subprocess.run([str(bra)], input='\n'.join(instrumented) + '\n',
                                text=True, capture_output=True, timeout=30)
        assert result.returncode != 0 and 'assertion failed in ASSERT' in result.stderr
        assert '777' not in result.stdout.split()
        if selection == '{3,0,3}':
            assert 'division by zero' not in result.stderr
    try:
        qasm2qcx.convert('OPENQASM 3.0; const bit[2] bits="10"; let a=bits[0:1];'
                         ' bit[2] src="01"; int first=0; int last=1; a[first:last] ^= ~src[first:last];')
    except qasm2qcx.InvalidBitOperandException:
        pass
    else:
        raise AssertionError('Assignment through a constant alias must be rejected')
    print('Runtime expression bitwise compounds on alias ranges passed')


if __name__ == '__main__':
    main()
