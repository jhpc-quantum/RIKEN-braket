#!/usr/bin/env python3
"""Check runtime range copies to runtime ranges through bit aliases."""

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
    bits = tuple('BITS15:{}'.format(i) for i in range(4))
    for declaration, source in (('bit[4] src="1000";', 'src'),
                                ('const bit[4] src="1000";', 'src'),
                                ('bit[4] src="1000"; let s=src[{2,3}];', 's')):
        first, last = (2, 3) if source == 'src' else (0, 1)
        check_program(bra, declaration + f''' bit[4] bits="0000"; let a=bits[{{3,0,1}}];
            int i=0; int j=1; int first={first}; int last={last};
            a[i:j]={source}[first:last];''', bits, ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}];
        int i=0; int j=1; int first=2; int last=3; a[i:j]=bits[first:last];''',
        bits, ['1', '0', '0', '0'])
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,3}]; bit[2] src="10";
        int i=0; int j=2; int first=0; int last=1; a[i:2:j]=src[first:last];''',
        (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}]; bit[3] src="101";
        int i=0; int j=1; int first=0; int last=2; a[i:j]=src[first:last];''',
        (), [], diagnostic='assertion failed in ASSERT')
    for start, step, stop in ((2, -1, 1), (-3, 1, -2), (0, 2, 2)):
        for first, stride, last in ((0, 1, 1), (3, -1, 2), (-4, 2, -2)):
            expected = ['0'] * 4
            source_bits = [int(bit) for bit in reversed('1010')]
            destinations = range(start, stop + (1 if step > 0 else -1), step)
            sources = range(first, last + (1 if stride > 0 else -1), stride)
            for dst, src in zip(destinations, sources):
                expected[(3, 0, 1)[dst % 3]] = str(source_bits[src % 4])
            check_program(bra, f'''bit[4] bits="0000"; let a=bits[{{3,0,1}}]; bit[4] src="1010";
                int i={start}; int step={step}; int j={stop};
                int first={first}; int stride={stride}; int last={last};
                a[i:step:j]=src[first:stride:last];''', bits, expected)
    for destination, source in (('i:step:j', 'first:last'), ('i:j', 'first:step:last')):
        check_program(bra, f'''bit[4] bits="0000"; let a=bits[{{3,0,1}}]; bit[4] src="1010";
            int i=0; int j=1; int first=0; int last=1; int step=0;
            a[{destination}]=src[{source}];''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,1}]; let b=a[{2,0}];
        bit[4] src="1000"; int i=0; int j=1; int first=2; int last=3;
        b[i:j]=src[first:last];''', bits, ['0', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="0000"; bit[2] other="11"; let a=bits[{3,0}];
        bit[4] src="1000"; int i=0; int j=1; int first=2; int last=3;
        {let bits=other[0:1]; a[i:j]=src[first:last];}''',
        bits + ('OTHER31:0', 'OTHER31:1'), ['1', '0', '0', '0', '1', '1'])
    check_program(bra, '''bit[4] bits="0000"; bit[2] src="11"; int last=1;
        for int i in [0:last] {let a=bits[{3,0}]; a[i:i]=src[i:i];}''',
        bits, ['1', '0', '0', '1'])
    check_program(bra, '''bit[4] bits="1111"; let a=bits[1:2]; bit[2] src="10"; int zero=0;
        if(false) {a[1/zero:0]=src[1/zero:0];}''', bits, ['1', '1', '1', '1'])
    # Destination validation precedes evaluation of the source range.
    check_program(bra, '''bit[4] bits="0000"; let a=bits[{3,0,3}]; bit[2] src="10";
        int i=0; int j=2; int zero=0; a[i:2:j]=src[1/zero:1];''',
        (), [], diagnostic='assertion failed in ASSERT')
    # Instrument the generated destination write and check that neither a
    # mapped duplicate nor a length mismatch can reach even the first write.
    for target, bounds, stop, source_stop in (('{3,0,3}', 'i:2:j', 2, 1),
                                               ('{3,0,1}', 'i:j', 1, 2)):
        program = f'''OPENQASM 3.0; bit[4] bits="1111"; let a=bits[{target}];
            bit[3] src="101"; int i=0; int j={stop}; int first=0;
            int last={source_stop}; a[{bounds}]=src[first:last];'''
        lines = qasm2qcx.convert(program)
        marker_count = 0
        instrumented = []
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
                         ' bit[2] src="01"; int i=0; int j=1; a[i:j]=src[i:j];')
    except qasm2qcx.InvalidBitOperandException:
        pass
    else:
        raise AssertionError('Assignment through a constant alias must be rejected')
    print('Runtime range to alias-range copy checks passed')


if __name__ == '__main__':
    main()
