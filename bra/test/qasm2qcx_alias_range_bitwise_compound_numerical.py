#!/usr/bin/env python3
"""Check bitwise compounds on runtime ranges through bit aliases."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    outputs = tuple('BITS15:{}'.format(i) for i in range(4))
    for operator in ('&=', '|=', '^='):
        for pattern in range(16):
            original = [(pattern >> i) & 1 for i in range(4)]
            expected = original.copy()
            for dst, src in ((3, 0), (0, 3)):
                if operator == '&=':
                    expected[dst] = original[dst] & original[src]
                elif operator == '|=':
                    expected[dst] = original[dst] | original[src]
                else:
                    expected[dst] = original[dst] ^ original[src]
            check_program(bra, f'''bit[4] bits="{pattern:04b}"; let a=bits[{{3,0,1}}];
                int first=0; int last=1; a[first:last] {operator} bits[{{0,3}}];''',
                outputs, [str(bit) for bit in expected])
        for start, step, stop in ((2, -1, 1), (-3, 1, -2), (0, 2, 2)):
            original = [0, 1, 0, 1]
            expected = original.copy()
            for dst, rhs in zip(range(start, stop + (1 if step > 0 else -1), step), (0, 1)):
                position = (3, 0, 1)[dst % 3]
                expected[position] = {'&=': original[position] & rhs,
                                      '|=': original[position] | rhs,
                                      '^=': original[position] ^ rhs}[operator]
            check_program(bra, f'''bit[4] bits="1010"; let a=bits[{{3,0,1}}];
                int first={start}; int step={step}; int last={stop};
                a[first:step:last] {operator} "10";''', outputs, [str(bit) for bit in expected])
        for first, step, last in ((0, 0, 1), (0, 1, 3), (2, 1, 0), (0, 1, 2)):
            check_program(bra, f'''bit[4] bits="1010"; let a=bits[{{3,0,1}}];
                int first={first}; int step={step}; int last={last};
                a[first:step:last] {operator} "10";''', (), [], diagnostic='assertion failed in ASSERT')
        check_program(bra, f'''bit[4] bits="1010"; let a=bits[{{3,0,3}}];
            int first=0; int last=2; a[first:2:last] {operator} "10";''',
            (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}]; let b=a[{2,0}];
        int first=0; int last=1; b[first:last] |= "10";''', outputs, ['0', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="0000"; bit[2] other="11"; let a=bits[{3,0}];
        int first=0; int last=1; {let bits=other[0:1]; a[first:last] |= "10";}''',
        outputs + ('OTHER31:0', 'OTHER31:1'), ['1', '0', '0', '0', '1', '1'])
    check_program(bra, '''bit[4] bits="0000"; int last=1;
        for int i in [0:last] {let a=bits[{3,0}]; a[i:i] |= "1";}''',
        outputs, ['1', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="1111"; let a=bits[1:2]; int zero=0;
        if(false) {a[1/zero:0] ^= "10";}''', outputs, ['1', '1', '1', '1'])
    try:
        qasm2qcx.convert('OPENQASM 3.0; const bit[2] bits="10"; let a=bits[0:1];'
                         ' int first=0; int last=1; a[first:last] ^= "01";')
    except qasm2qcx.InvalidBitOperandException:
        pass
    else:
        raise AssertionError('Assignment through a constant alias must be rejected')
    print('Runtime alias-range bitwise compound checks passed')


if __name__ == '__main__':
    main()
