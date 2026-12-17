#!/usr/bin/env python3
"""Execute runtime angle-bit range shift assignments through bra (#852)."""

import argparse
import pathlib
import resource

from qasm2qcx_mutable_angle_array_numerical import check_gate_program
from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    cases = ((1, 1, 3, 0x8c, 0), (6, -2, 2, 0xb1, 1),
             (-4, 1, -2, 0x53, 2), (0, 2, 4, 0xff, 3),
             (7, -3, 1, 0x40, 5))
    for start, step, stop, original, distance in cases:
        positions = [p % 8 for p in range(start, stop + (1 if step > 0 else -1), step)]
        bits = [(original >> p) & 1 for p in positions]
        for op in ('<<=', '>>='):
            expected = original
            for offset, position in enumerate(positions):
                source = offset - distance if op == '<<=' else offset + distance
                bit = bits[source] if 0 <= source < len(bits) else 0
                expected = (expected & ~(1 << position)) | (bit << position)
            check_program(bra, f'''angle[8] phase=angle[8]("{original:08b}");
                int first={start}; int stride={step}; int last={stop}; int distance={distance};
                phase[first:stride:last] {op} distance;''', ('PHASE31',), [str(expected)])

    for op in ('<<=', '>>='):
        check_program(bra, '''angle[8] phase=angle[8]("11111111");
            int first=1; int last=3; uint count=uint(-1);
            phase[first:last] ''' + op + ''' count;''', ('PHASE31',), ['241'])
        check_program(bra, '''angle[4] phase=angle[4]("1001"); int first=0; int last=3;
            phase[first:last] ''' + op + ''' popcount(phase[0:3]);''',
            ('PHASE31',), ['4' if op == '<<=' else '2'])

    check_program(bra, '''array[angle[8],2] a={angle[8]("00000001"),angle[8]("10000110")};
        int element=1; int first=1; int last=3; a[element][first:last] <<= 1;''',
        ('A1:0', 'A1:1'), ['1', '140'])
    for source in ('a', 'a[0:1]', 'a[from:1]'):
        check_program(bra, '''array[angle[4],2] a={angle[4]("1001"),angle[4]("0011")};
            int from=0; int first=0; int last=3; angle[4] result=0.0;
            for angle[4] value in ''' + source + ''' {value[first:last] >>= 1; result+=value;}''',
            ('RESULT63', 'A1:0', 'A1:1'), ['5', '9', '3'])

    check_program(bra, '''array[angle[4],1] a={angle[4]("1001")};
        int first=0; int last=3; angle[8] result=0.0;
        for angle[8] value in a {for angle[4] value in a {value[first:last] <<= 1;}
            value[first:last] >>= 1; result=value;}''', ('RESULT63', 'A1:0'), ['144', '9'])

    # Reentry uses freshly initialized snapshot and result buffers.
    check_program(bra, '''angle[8] phase=angle[8]("11111111"); int first=0; int last=3; int i=0;
        while(i<2) {phase[first:last] >>= 1; first=4; last=5; i+=1;}''',
        ('PHASE31',), ['215'])

    for op in ('<<=', '>>='):
        for declaration in ('int first=0; int stride=0; int last=2;',
                            'int first=7; int stride=1; int last=9;',
                            'int first=-1; int stride=8; int last=7;'):
            prefix = 'angle[8] phase=0.0; ' + declaration
            body = 'phase[first:stride:last] ' + op + ' 1;'
            check_program(bra, prefix + 'if(false) {' + body + '}', ('PHASE31',), ['0'])
            check_program(bra, prefix + body, (), [], diagnostic='assertion failed in ASSERT')
        prefix = 'angle[8] phase=0.0; int first=0; int last=2; int count=-1; '
        body = 'phase[first:last] ' + op + ' count;'
        check_program(bra, prefix + 'if(false) {' + body + '}', ('PHASE31',), ['0'])
        check_program(bra, prefix + body, (), [], diagnostic='assertion failed in ASSERT')
        prefix = 'angle[8] phase=0.0; int first=0; int last=2; int zero=0; '
        check_program(bra, prefix + 'phase[first:last] ' + op + ' (1/zero);', (), [],
                      diagnostic='integer division by zero')
        # Invalid destination positions fail before a count expression is evaluated.
        prefix = 'angle[8] phase=0.0; int first=-1; int stride=8; int last=7; int zero=0; '
        check_program(bra, prefix + 'phase[first:stride:last] ' + op + ' (1/zero);', (), [],
                      diagnostic='assertion failed in ASSERT')

    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=pi; int first=3; int last=3;
        p(phase) q; phase[first:last] <<= 1; h q; bit result=measure q;''', '1')
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=pi; int first=3; int last=3;
        phase[first:last] <<= 1; p(phase) q; h q; bit result=measure q;''', '0')
    print('Runtime angle-range shift numerical checks passed')


if __name__ == '__main__':
    main()
