#!/usr/bin/env python3
"""Check runtime alias-range sources assigned to bit-alias selections."""

import argparse
import pathlib
import resource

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
                rhs = original[source]
                expected[destination] = {'=': rhs, '&=': original[destination] & rhs,
                                         '|=': original[destination] | rhs,
                                         '^=': original[destination] ^ rhs}[operator]
            for target in ('a[0:1]', 'a[{i,j}]'):
                check_program(bra, f'''bit[4] bits="{pattern:04b}"; let a=bits[{{3,0}}];
                    let s=bits[{{0,3}}]; int i=0; int j=1; int first=0; int last=1;
                    {target} {operator} s[first:last];''', outputs, [str(bit) for bit in expected])
    for declaration in ('bit[4] src="1000";', 'const bit[4] src="1000";'):
        check_program(bra, declaration + ''' let s=src[{3,3}]; bit[4] bits="0000";
            let a=bits[{3,0}]; int i=0; int j=1; int first=0; int last=1;
            a[{i,j}]=s[first:last];''', outputs, ['1', '0', '0', '1'])
        for operator in ('=', '&=', '|=', '^='):
            for first, stride, last in ((2, -1, 1), (-3, 1, -2), (0, 2, 2)):
                source_positions = (3, 0, 3)
                source_bits = (0, 0, 0, 1)
                original = [0, 1, 0, 1]
                expected = original.copy()
                for destination, index in zip((3, 0), range(first, last + stride, stride)):
                    rhs = source_bits[source_positions[index % 3]]
                    expected[destination] = {'=': rhs, '&=': original[destination] & rhs,
                                             '|=': original[destination] | rhs,
                                             '^=': original[destination] ^ rhs}[operator]
                for target in ('a[0:1]', 'a[{i,j}]'):
                    check_program(bra, declaration + f''' let s=src[{{3,0,3}}];
                        bit[4] bits="1010"; let a=bits[{{3,0,1}}]; int i=0; int j=1;
                        int first={first}; int step={stride}; int last={last};
                        {target} {operator} s[first:step:last];''', outputs,
                                  [str(bit) for bit in expected])
    check_program(bra, '''bit[4] src="1000"; let sa=src[{3,0,3}]; let s=sa[{1,0}];
        bit[4] bits="1010"; let a=bits[{3,0,1}]; let b=a[{2,0}];
        int first=0; int last=1; b[0:1]=s[first:last];''', outputs, ['0', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; let s=bits[{0,3}];
        bit[2] other="11"; int first=0; int last=1;
        { let bits=other[0:1]; a[0:1]=s[first:last]; }''', outputs,
                  ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="0000"; bit[2] src="11"; int last=1;
        for int i in [0:last] { let a=bits[{3,0}]; let s=src; a[{i}]=s[i:i]; }''',
                  outputs, ['1', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="1111"; let a=bits[1:2]; bit[2] src="10";
        let s=src; int zero=0; if (false) { a[{1/zero,0}]=s[1/zero:0]; }''',
                  outputs, ['1', '1', '1', '1'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,3}]; bit[4] src="1000";
        let s=src[{3,0}]; int i=0; int j=2; int first=0; int last=1;
        a[{i,j}]=s[first:last];''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0}]; bit[4] src="1000";
        let s=src[{3,0,3}]; int i=0; int j=1; int first=0; int last=2;
        a[{i,j}]=s[first:last];''', (), [], diagnostic='assertion failed in ASSERT')
    for target in ('a[0:1]', 'a[{i,j}]'):
        source = f'''const bit[2] bits="10"; let a=bits[0:1]; bit[2] src="10";
            let s=src[0:1]; int i=0; int j=1; int first=0; int last=1;
            {target}=s[first:last];'''
        try:
            qasm2qcx.convert('OPENQASM 3.0; ' + source)
        except qasm2qcx.InvalidBitOperandException:
            pass
        else:
            raise RuntimeError(f'Expected rejection of constant destination: {source}')
    try:
        qasm2qcx.convert('''OPENQASM 3.0; bit[4] bits="0000"; let a=bits[{3,0,3}];
            bit[2] src="10"; let s=src; int first=0; int last=1;
            a[{0,2}]=s[first:last];''')
    except qasm2qcx.InvalidBitOperandException:
        pass
    else:
        raise RuntimeError('Expected rejection of repeated static destination')
    for source_range in ('first:step:last', 'first:last'):
        setup = ('int first=0; int step=0; int last=1;' if 'step' in source_range
                 else 'int first=0; int last=3;')
        check_program(bra, f'''bit[4] bits="0000"; let a=bits[0:1]; bit[2] src="10";
            let s=src; {setup} a[0:1]=s[{source_range}];''', (), [],
                      diagnostic='assertion failed in ASSERT')
    print('Runtime alias ranges to alias selections passed')


if __name__ == '__main__':
    main()
