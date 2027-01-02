#!/usr/bin/env python3
"""Check UINT casts of runtime ranges through bit aliases."""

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
    expressions = (('s[first:last]', 1), ('~s[first:last]', 2),
                   ('s[first:last] << 1', 2), ('rotl(s[first:last],1)', 2),
                   ('rotr(s[first:last],1)', 2), ('s[first:last] & src[first:last]', 0),
                   ('s[first:last] | src[first:last]', 1), ('s[first:last] ^ src[first:last]', 1),
                   ('(~s[first:last]) ^ (s[first:last] | "01")', 3))
    for declaration in ('bit[4] src="1000";', 'const bit[4] src="1000";'):
        for expression, expected in expressions:
            check_program(bra, declaration + f''' let s=src[{{3,0,3}}]; int first=0; int last=1;
                uint[2] n=uint[2]({expression});''', ('N1',), [str(expected)])
        check_program(bra, declaration + ''' let s=src[{3,0,3}]; int first=0; int last=2;
            uint[3] n=uint[3](s[first:last]);''', ('N1',), ['5'])
        check_program(bra, declaration + ''' let s=src[{3,0,3}]; int first=0; int last=2;
            int[3] n=int[3](s[first:last]);''', ('N1',), ['-3'])
        check_program(bra, declaration + ''' let s=src[{3,0,3}]; int first=0; int last=1;
            int[2] n=int[2](~s[first:last]);''', ('N1',), ['-2'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0,3}]; int first=0; int last=2;
        uint[2] n=uint[2](s[first:last]);''', (), [], diagnostic='assertion failed in ASSERT')
    for first, step, last in ((2, -1, 1), (-3, 1, -2), (0, 2, 2)):
        positions = [(3, 0, 3)[index % 3]
                     for index in range(first, last + (1 if step > 0 else -1), step)]
        expected = sum(((8 >> index) & 1) << offset for offset, index in enumerate(positions))
        check_program(bra, f'''bit[4] src="1000"; let s=src[{{3,0,3}}];
            int first={first}; int step={step}; int last={last};
            uint[2] n=uint[2](s[first:step:last]);''', ('N1',), [str(expected)])
    width = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    pattern = (1 << (width - 1)) | 1
    for declaration in ('bit', 'const bit'):
        check_program(bra, f'''{declaration}[{width}] src="{pattern:0{width}b}"; let s=src;
            int first=0; int last={width - 1}; uint[{width}] n=uint[{width}](s[first:last]);''',
            ('N1',), [str(pattern)])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0,3}]; let t=s[{1,0}];
        int first=0; int last=1; uint[2] n=uint[2](t[first:last]);''', ('N1',), ['2'])
    check_program(bra, '''bit[4] src="1000"; bit[2] other="11"; let s=src[{3,0}];
        int first=0; int last=1; uint[2] n=0;
        {let src=other[0:1]; n=uint[2](s[first:last]);}''', ('N1',), ['1'])
    check_program(bra, '''bit[4] s="0000"; bit[4] other="1000"; int first=0; int last=1; uint[2] n=0;
        {let s=other[{3,0}]; n=uint[2](s[first:last]);}''', ('N1',), ['1'])
    check_program(bra, '''bit[4] src="1000"; int last=1; uint total=0;
        for int i in [0:last] {let s=src[{3,0}]; total+=uint[1](s[i:i]);}''', ('TOTAL31',), ['1'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0}]; int first=0; int last=1;
        uint[2] n=uint[2](rotl(s[first:last],uint[2](s[first:last])));''', ('N1',), ['2'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0}]; int first=0; int last=1;
        src[0:1]=bit[2](uint[2](s[first:last]));''',
        tuple(f'SRC7:{i}' for i in range(4)), ['1', '0', '0', '1'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0}]; int zero=0; uint[2] n=2;
        if(false) {n=uint[2](s[1/zero:0]);}''', ('N1',), ['2'])
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0}]; int zero=0;
        bool b=false && (uint[2](s[1/zero:0]) == 0);''', ('B1',), ['0'])
    for first, step, last in ((0, 0, 1), (0, 1, 3), (2, 1, 0)):
        check_program(bra, f'''bit[4] src="1000"; let s=src[{{3,0,3}}];
            int first={first}; int step={step}; int last={last};
            uint[2] n=uint[2](s[first:step:last]);''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0}]; int first=0; int last=1; int zero=0;
        uint[2] n=uint[2]((s[first:last] << 9) << (1/zero));''',
        (), [], diagnostic='division by zero')
    try:
        qasm2qcx.convert(f'''OPENQASM 3.0; bit[4] src="1000"; let s=src[{{3,0}}]; int i=0; int j=1;
            uint[{width + 1}] n=uint[{width + 1}](s[i:j]);''')
    except qasm2qcx.UnsupportedOpenQASMError:
        pass
    else:
        raise AssertionError('A cast wider than native UINT must be rejected')
    # Alias width mismatches fail before any destination assignment.
    program = '''OPENQASM 3.0; bit[4] src="1000"; let s=src[{3,0,3}]; int first=0; int last=2;
        uint[2] n=uint[2](s[first:last]);'''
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
    assert '777' not in result.stdout.split()
    check_program(bra, '''bit[4] src="1000"; let s=src[{3,0}]; int first=0; int last=2; int zero=0;
        uint[2] n=uint[2](s[first:last] << (1/zero));''',
        (), [], diagnostic='assertion failed in ASSERT')
    print('Runtime alias-range UINT cast checks passed')


if __name__ == '__main__':
    main()
