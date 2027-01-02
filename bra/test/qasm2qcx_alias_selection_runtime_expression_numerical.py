#!/usr/bin/env python3
"""Check computed runtime expressions assigned through bit-alias selections."""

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
    for operator in ('=', '&=', '|=', '^='):
        for pattern in (0, 1, 8, 9):
            original = [(pattern >> i) & 1 for i in range(4)]
            expected = original.copy()
            for destination, source in ((3, 0), (0, 3)):
                rhs = original[source] ^ 1
                expected[destination] = {'=': rhs, '&=': original[destination] & rhs,
                                         '|=': original[destination] | rhs,
                                         '^=': original[destination] ^ rhs}[operator]
            for target in ('a[0:1]', 'a[{i,j}]'):
                for rhs in ('~bits[lo:stride:hi]', '~s[i:j]'):
                    check_program(bra, f'''bit[4] bits="{pattern:04b}"; let a=bits[{{3,0}}];
                        let s=bits[{{0,3}}]; int i=0; int j=1; int lo=0; int stride=3; int hi=3;
                        {target} {operator} {rhs};''', outputs, [str(bit) for bit in expected])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,3}]; bit[4] src="1010";
        int i=0; int j=2; int lo=0; int hi=1; a[{i,j}]=~src[lo:hi];''',
        (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}]; bit[4] src="1010";
        int i=0; int j=1; int lo=0; int hi=2; a[{i,j}]=~src[lo:hi];''',
        (), [], diagnostic='assertion failed in ASSERT')
    for target in ('a[0:1]', 'a[{i,j}]'):
        check_program(bra, f'''const bit[4] src="1000"; let s=src[{{3,0,3}}];
            bit[4] bits="0000"; let a=bits[{{3,0,1}}]; int i=0; int j=1;
            {target}=rotl(~s[i:j],1);''', outputs, ['0', '0', '0', '1'])
        check_program(bra, f'''bit[4] bits="0000"; let a=bits[{{3,0,1}}]; bit[4] src="1010";
            int i=0; int j=1; int lo=0; int hi=1; int upper=2;
            {target} ^= src[lo:hi] ^ bits[lo:upper];''', (), [],
            diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}]; let b=a[{2,0}]; bit[4] src="1000";
        int lo=2; int hi=3; b[0:1]=~src[lo:hi];''', outputs, ['0', '1', '0', '0'])
    check_program(bra, '''bit[4] bits="0000"; bit[2] other="11"; let a=bits[{3,0}]; bit[4] src="1000";
        int i=0; int j=1; int lo=2; int hi=3;
        {let bits=other[0:1]; a[{i,j}]=~src[lo:hi];}''',
        outputs + ('OTHER31:0', 'OTHER31:1'), ['0', '0', '0', '1', '1', '1'])
    check_program(bra, '''bit[4] bits="0000"; bit[2] src="00"; int last=1;
        for int i in [0:last] {let a=bits[{3,0}]; a[{i}]=~src[i:i];}''',
        outputs, ['1', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="1111"; let a=bits[1:2]; bit[2] src="10"; int zero=0;
        if(false) {a[{1/zero,0}]=~src[1/zero:0];}''', outputs, ['1', '1', '1', '1'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0}]; bit[2] src="10";
        uint i=uint(-1); int lo=0; int hi=1; a[{i,1}]=~src[lo:hi];''',
        (), [], diagnostic='UINT to INT conversion out of range')
    # Duplicate destinations must fail before an invalid RHS is evaluated or
    # any selected bit is written.
    program = '''OPENQASM 3.0; bit[4] bits="1111"; let a=bits[{3,0,3}]; bit[4] src="1010";
        int i=0; int j=2; int lo=0; int hi=1; int zero=0;
        a[{i,j}]=src[lo:hi] << (1/zero);'''
    lines = qasm2qcx.convert(program)
    instrumented = []
    markers = 0
    for line in lines:
        if line.startswith('LET BITS15:QASM2QCX_'):
            instrumented.append('PRINTLN 777')
            markers += 1
        instrumented.append(line)
    assert markers == 2
    result = subprocess.run([str(bra)], input='\n'.join(instrumented) + '\n',
                            text=True, capture_output=True, timeout=30)
    assert result.returncode != 0 and 'assertion failed in ASSERT' in result.stderr
    assert 'division by zero' not in result.stderr and '777' not in result.stdout.split()
    for target in ('a[0:1]', 'a[{i,j}]'):
        program = ('OPENQASM 3.0; const bit[2] bits="10"; let a=bits[0:1]; bit[2] src="01";'
                   f' int i=0; int j=1; {target}=~src[i:j];')
        try:
            qasm2qcx.convert(program)
        except qasm2qcx.InvalidBitOperandException:
            pass
        else:
            raise AssertionError('Assignment through a constant alias must be rejected')
    try:
        qasm2qcx.convert('OPENQASM 3.0; bit[4] bits; let a=bits[{3,0,3}]; bit[2] src="01";'
                         ' int i=0; int j=1; a[{0,2}]=~src[i:j];')
    except qasm2qcx.InvalidBitOperandException:
        pass
    else:
        raise AssertionError('Static mapped duplicate destinations must be rejected')
    print('Runtime expressions to alias selections passed')


if __name__ == '__main__':
    main()
