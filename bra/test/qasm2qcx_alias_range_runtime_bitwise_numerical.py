#!/usr/bin/env python3
"""Check bitwise compounds between runtime ranges through bit aliases."""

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
    outputs = tuple('BITS15:{}'.format(i) for i in range(4))
    for operator in ('&=', '|=', '^='):
        for pattern in (0, 1, 8, 9, 10, 15):
            original = [(pattern >> i) & 1 for i in range(4)]
            expected = original.copy()
            for dst, src in ((3, 0), (0, 3)):
                expected[dst] = {'&=': original[dst] & original[src],
                                 '|=': original[dst] | original[src],
                                 '^=': original[dst] ^ original[src]}[operator]
            for declaration, source in (('', 'bits'), ('let s=bits[{0,3}];', 's')):
                # The named-register source selects positions 0 and 3 via a
                # runtime stride; the alias selects the same two positions.
                rhs = 'bits[first:stride:last]' if source == 'bits' else 's[i:j]'
                check_program(bra, f'''bit[4] bits="{pattern:04b}"; let a=bits[{{3,0}}];
                    {declaration} int i=0; int j=1; int first=0; int stride=3; int last=3;
                    a[i:j] {operator} {rhs};''', outputs, [str(bit) for bit in expected])
        for source_declaration in ('bit[4] src="1000";', 'const bit[4] src="1000";'):
            original = [0, 1, 0, 1]
            expected = original.copy()
            for dst in (3, 0):
                expected[dst] = {'&=': original[dst] & 1, '|=': original[dst] | 1,
                                 '^=': original[dst] ^ 1}[operator]
            check_program(bra, source_declaration + f''' let s=src[{{3,3}}];
                bit[4] bits="1010"; let a=bits[{{3,0}}]; int i=0; int j=1;
                a[i:j] {operator} s[i:j];''', outputs, [str(bit) for bit in expected])
        for start, step, stop in ((2, -1, 1), (-3, 1, -2), (0, 2, 2)):
            original = [0, 1, 0, 1]
            source = [0, 1, 0, 1]
            expected = original.copy()
            for dst, src in zip(range(start, stop + (1 if step > 0 else -1), step), (3, 1)):
                position = (3, 0, 1)[dst % 3]
                expected[position] = {'&=': original[position] & source[src],
                                      '|=': original[position] | source[src],
                                      '^=': original[position] ^ source[src]}[operator]
            check_program(bra, f'''bit[4] bits="1010"; let a=bits[{{3,0,1}}]; bit[4] src="1010";
                int i={start}; int step={step}; int j={stop}; int first=3; int stride=-2; int last=1;
                a[i:step:j] {operator} src[first:stride:last];''', outputs, [str(bit) for bit in expected])
        for destination, source, stop in (('i:2:j', 'first:last', 2),
                                           ('i:j', 'first:step:last', 1),
                                           ('i:j', 'first:last', 1),
                                           ('i:j', 'first:last', 4)):
            check_program(bra, f'''bit[4] bits="1010"; let a=bits[{{3,0,3}}]; bit[4] src="1010";
                int i=0; int j={stop}; int first=0; int step=0; int last=3;
                a[{destination}] {operator} src[{source}];''', (), [],
                diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}]; let b=a[{2,0}];
        bit[4] src="1000"; int i=0; int j=1; int first=2; int last=3;
        b[i:j] |= src[first:last];''', outputs, ['0', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="0000"; bit[2] other="11"; let a=bits[{3,0}];
        bit[4] src="1000"; int i=0; int j=1; int first=2; int last=3;
        {let bits=other[0:1]; a[i:j] |= src[first:last];}''',
        outputs + ('OTHER31:0', 'OTHER31:1'), ['1', '0', '0', '0', '1', '1'])
    check_program(bra, '''bit[4] bits="0000"; bit[2] src="11"; int last=1;
        for int i in [0:last] {let a=bits[{3,0}]; a[i:i] |= src[i:i];}''',
        outputs, ['1', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="1111"; let a=bits[1:2]; bit[2] src="10"; int zero=0;
        if(false) {a[1/zero:0] ^= src[1/zero:0];}''', outputs, ['1', '1', '1', '1'])
    # Instrument the destination store: both mapped duplicates and a source
    # length mismatch must fail before the first register write.
    for target, bounds, stop, source_stop in (('{3,0,3}', 'i:2:j', 2, 1),
                                               ('{3,0,1}', 'i:j', 1, 2)):
        program = f'''OPENQASM 3.0; bit[4] bits="1111"; let a=bits[{target}];
            bit[3] src="101"; int i=0; int j={stop}; int first=0; int last={source_stop};
            a[{bounds}] ^= src[first:last];'''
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
    for source in ('src[i:j]', 's[i:j]'):
        program = ('OPENQASM 3.0; const bit[2] bits="10"; let a=bits[0:1];'
                   ' bit[2] src="01"; let s=src[0:1]; int i=0; int j=1; '
                   f'a[i:j] ^= {source};')
        try:
            qasm2qcx.convert(program)
        except qasm2qcx.InvalidBitOperandException:
            pass
        else:
            raise AssertionError('Assignment through a constant alias must be rejected')
    print('Runtime alias-range bitwise range-copy checks passed')


if __name__ == '__main__':
    main()
