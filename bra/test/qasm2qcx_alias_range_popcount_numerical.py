#!/usr/bin/env python3
"""Check popcount on runtime ranges through bit aliases."""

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
    expressions = (('s[first:last]', 1), ('~s[first:last]', 1),
                   ('s[first:last] << 1', 1), ('s[first:last] >> 1', 0),
                   ('rotl(s[first:last],1)', 1), ('s[first:last] ^ "10"', 2),
                   ('(~s[first:last]) ^ (s[first:last] | "01")', 2))
    for declaration in ('bit[4] src="1000";', 'const bit[4] src="1000";'):
        for expression, expected in expressions:
            check_program(bra, declaration + f''' let s=src[{{3,0,3}}]; int first=0; int last=1;
                uint n=popcount({expression});''', ('N1',), [str(expected)])
        check_program(bra, declaration + ''' let s=src[{3,0,3}]; int first=0; int last=2;
            uint n=popcount(s[first:last]);''', ('N1',), ['2'])
        for first, step, last in ((2, -1, 1), (-3, 1, -2), (0, 2, 2)):
            selected = [(8 >> (3, 0, 3)[index % 3]) & 1
                        for index in range(first, last + (1 if step > 0 else -1), step)]
            for expression, expected in (('s[first:step:last]', sum(selected)),
                                         ('~s[first:step:last]', len(selected) - sum(selected))):
                check_program(bra, declaration + f''' let s=src[{{3,0,3}}];
                    int first={first}; int step={step}; int last={last};
                    uint n=popcount({expression});''', ('N1',), [str(expected)])
        check_program(bra, declaration + ''' let s=src[{3,0,3}]; let t=s[{1,0}];
            int first=0; int last=1; uint n=popcount(~t[first:last]);''', ('N1',), ['1'])
    check_program(bra, '''bit[4] src="1000"; bit[2] other="11"; let s=src[{3,0}];
        int first=0; int last=1; uint n=0;
        {let src=other[0:1]; n=popcount(s[first:last]);}''', ('N1',), ['1'])
    check_program(bra, '''bit[4] s="0000"; bit[4] other="1000"; int first=0; int last=1; uint n=0;
        {let s=other[{3,0}]; n=popcount(s[first:last]);}''', ('N1',), ['1'])
    check_program(bra, '''bit[4] src="1000"; int last=1; uint total=0;
        for int i in [0:last] {let s=src[{3,0}]; total+=popcount(s[i:i]);}''', ('TOTAL31',), ['1'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0}]; int zero=0; uint n=7;
        if(false) {n=popcount(s[1/zero:0]);}''', ('N1',), ['7'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0}]; int zero=0;
        bool b=false && (popcount(~s[1/zero:0]) > 0);''', ('B1',), ['0'])
    for first, step, last in ((0, 0, 1), (0, 1, 3), (2, 1, 0)):
        check_program(bra, f'''bit[4] src="1000"; let s=src[{{3,0,3}}];
            int first={first}; int step={step}; int last={last};
            uint n=popcount(s[first:step:last]);''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0}]; int first=0; int last=1; int n=-1;
        uint result=popcount(s[first:last] << n);''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0}]; int first=0; int last=1; int zero=0;
        uint result=popcount((s[first:last] << 9) << (1/zero));''', (), [], diagnostic='division by zero')
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0,3}]; int first=0; int last=1;
        int lo=0; int hi=2; uint n=popcount(s[first:last] ^ src[lo:hi]);''',
        (), [], diagnostic='assertion failed in ASSERT')
    # Invalid alias bounds must fail before a later RHS division or result write.
    program = '''OPENQASM 3.0; bit[4] src="1000"; let s=src[{3,0}];
        int first=0; int last=2; int zero=0;
        uint n=popcount(s[first:last] ^ (s[first:last] << (1/zero)));'''
    lines = qasm2qcx.convert(program)
    instrumented = []
    markers = 0
    for line in lines:
        if line.startswith('LET N1 :='):
            instrumented.append('PRINTLN 777')
            markers += 1
        instrumented.append(line)
    assert markers == 1
    result = subprocess.run([str(bra)], input='\n'.join(instrumented) + '\n',
                            text=True, capture_output=True, timeout=30)
    assert result.returncode != 0 and 'assertion failed in ASSERT' in result.stderr
    assert 'division by zero' not in result.stderr and '777' not in result.stdout.split()
    print('Runtime alias-range popcount checks passed')


if __name__ == '__main__':
    main()
