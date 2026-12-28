#!/usr/bin/env python3
"""Check runtime alias-range leaves in register expressions."""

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
    for declaration in ('bit[4] src="1000";', 'const bit[4] src="1000";'):
        check_program(bra, declaration + ''' let s=src[{3,0,3}]; bit[2] result;
            int first=0; int last=1; result=~s[first:last];''',
            ('RESULT63:0', 'RESULT63:1'), ['0', '1'])
        check_program(bra, declaration + ''' let s=src[{3,0,3}]; bit[4] flags="0000";
            let a=flags[{3,0}]; int first=0; int last=1; a[first:last]=~s[first:last];''',
            ('FLAGS31:0', 'FLAGS31:3'), ['1', '0'])
        check_program(bra, declaration + ''' let s=src[{3,3}]; bit[2] result="11";
            int first=0; int last=1; result=~s[first:last];''',
            ('RESULT63:0', 'RESULT63:1'), ['0', '0'])
    check_program(bra, '''bit[4] bits="1000"; let s=bits[{3,0}]; let a=bits[{3,0}];
        int first=0; int last=1; a[first:last] ^= ~s[first:last];''',
        ('BITS15:0', 'BITS15:3'), ['1', '1'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0,3}]; bit[2] result;
        int first=0; int last=1; result=rotl(~s[first:last],1);''',
        ('RESULT63:0', 'RESULT63:1'), ['1', '0'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0,3}]; bit[2] result;
        int first=0; int last=1; result=~s[first:last] ^ s[first:last];''',
        ('RESULT63:0', 'RESULT63:1'), ['1', '1'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0,3}]; bit[4] out="0000";
        int first=0; int last=1; out[{first,last}]=~s[first:last];''',
        ('OUT7:0', 'OUT7:1'), ['0', '1'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0,3}]; bit[4] out="0000";
        int first=0; int last=1; out[first:last] |= ~s[first:last];''',
        ('OUT7:0', 'OUT7:1'), ['0', '1'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0,3}]; bit[4] flags="0000";
        let a=flags[{3,0}]; int first=0; int last=1; a[first:last] |= rotl(s[first:last],1);''',
        ('FLAGS31:0', 'FLAGS31:3'), ['1', '0'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0,3}]; int first=0; int last=1;
        bool same=(~s[first:last]=="10");
        uint n=popcount((~s[first:last]) ^ (s[first:last] | "01"));''',
        ('SAME15', 'N1'), ['1', '2'])
    for first, step, last in ((2, -1, 1), (-3, 1, -2), (0, 2, 2)):
        raw = range(first, last + (1 if step > 0 else -1), step)
        mapped = [(3, 0, 3)[i % 3] for i in raw]
        expected = [str(1 ^ ((8 >> index) & 1)) for index in mapped]
        check_program(bra, f'''bit[4] src="1000"; let s=src[{{3,0,3}}]; bit[2] result;
            int first={first}; int step={step}; int last={last}; result=~s[first:step:last];''',
            ('RESULT63:0', 'RESULT63:1'), expected)
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0,3}]; let t=s[{1,0}]; bit[2] result;
        int first=0; int last=1; result=~t[first:last];''', ('RESULT63:0', 'RESULT63:1'), ['1', '0'])
    check_program(bra, '''bit[4] src="1000"; bit[2] other="11"; let s=src[{3,0}]; bit[2] result;
        int first=0; int last=1; {let src=other[0:1]; result=~s[first:last];}''',
        ('RESULT63:0', 'RESULT63:1', 'OTHER31:0', 'OTHER31:1'), ['0', '1', '1', '1'])
    check_program(bra, '''bit[4] s="0000"; bit[4] other="1000"; bit[2] result;
        int first=0; int last=1; {let s=other[{3,0}]; result=~s[first:last];}''',
        ('RESULT63:0', 'RESULT63:1'), ['0', '1'])
    check_program(bra, '''bit[4] src="0000"; bit[2] result="00"; int last=1;
        for int i in [0:last] {let s=src[{3,0}]; result[i:i]=~s[i:i];}''',
        ('RESULT63:0', 'RESULT63:1'), ['1', '1'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0}]; bit[2] result="11"; int zero=0;
        if(false) {result=~s[1/zero:0];}''', ('RESULT63:0', 'RESULT63:1'), ['1', '1'])
    for first, step, last in ((0, 0, 1), (0, 1, 3), (2, 1, 0)):
        check_program(bra, f'''bit[4] src="1000"; let s=src[{{3,0,3}}]; bit[2] result;
            int first={first}; int step={step}; int last={last}; result=~s[first:step:last];''',
            (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0,3}]; bit[2] result;
        int first=0; int last=2; result=~s[first:last];''', (), [],
        diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0,3}]; bit[2] result;
        int first=0; int last=1; int lo=0; int hi=2;
        result=~s[first:last] ^ src[lo:hi];''', (), [], diagnostic='assertion failed in ASSERT')
    # An invalid mapped destination must fail before evaluating the RHS.
    program = '''OPENQASM 3.0; bit[4] src="1000"; let s=src[{3,0}]; bit[4] flags="1111";
        let a=flags[{3,0,3}]; int first=0; int last=2; int lo=0; int hi=1; int zero=0;
        a[first:2:last]=s[lo:hi] << (1/zero);'''
    lines = qasm2qcx.convert(program)
    instrumented = []
    markers = 0
    for line in lines:
        if line.startswith('LET FLAGS31:QASM2QCX_'):
            instrumented.append('PRINTLN 777')
            markers += 1
        instrumented.append(line)
    assert markers == 1
    result = subprocess.run([str(bra)], input='\n'.join(instrumented) + '\n',
                            text=True, capture_output=True, timeout=30)
    assert result.returncode != 0 and 'assertion failed in ASSERT' in result.stderr
    assert 'division by zero' not in result.stderr and '777' not in result.stdout.split()
    print('Runtime alias-range expression source checks passed')


if __name__ == '__main__':
    main()
