#!/usr/bin/env python3
"""Execute bitwise compounds on runtime angle-bit ranges (#850)."""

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

    cases = ((1, 1, 3, 0x8c, 5), (6, -2, 2, 0xb1, 6),
             (-4, 1, -2, 0x53, 5), (0, 2, 4, 0xff, 2))
    for start, step, stop, original, rhs in cases:
        positions = list(range(start, stop + (1 if step > 0 else -1), step))
        for op in ('&=', '|=', '^='):
            expected = original
            for offset, raw_index in enumerate(positions):
                index = raw_index % 8
                old, incoming = (original >> index) & 1, (rhs >> offset) & 1
                result = old & incoming if op == '&=' else old | incoming if op == '|=' else old ^ incoming
                expected = (expected & ~(1 << index)) | (result << index)
            check_program(bra, f'''angle[8] phase=angle[8]("{original:08b}");
                int first={start}; int stride={step}; int last={stop}; bit[3] rhs="{rhs:03b}";
                phase[first:stride:last] {op} rhs;''', ('PHASE31',), [str(expected)])

    for op, expected in (('&=', 0), ('|=', 15), ('^=', 15)):
        check_program(bra, '''angle[4] phase=angle[4]("0011"); int first=0; int last=3;
            phase[first:last] ''' + op + ''' phase[3:-1:0];''', ('PHASE31',), [str(expected)])
    check_program(bra, '''array[angle[8],2] a={angle[8]("00000001"),angle[8]("10000000")};
        int element=1; int first=0; int last=2; bit[3] bits="101";
        a[element][first:last] ^= ~bits;''', ('A1:0', 'A1:1'), ['1', '130'])

    for source in ('a', 'a[0:1]', 'a[from:1]'):
        check_program(bra, '''array[angle[4],2] a={angle[4]("0011"),angle[4]("0101")};
            int from=0; int first=0; int last=3; angle[4] result=0.0;
            for angle[4] value in ''' + source + ''' {value[first:last] ^= value[3:-1:0]; result+=value;}''',
            ('RESULT63', 'A1:0', 'A1:1'), ['14', '3', '5'])

    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")};
        int first=0; int last=3; int visits=0; angle[4] total=0.0;
        for angle[4] value in a {value[first:last] |= "0100"; total+=value; visits+=1;
            if(visits==1) {a[1]=angle[4]("1000"); continue;} break;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['1', '1', '8'])
    check_program(bra, '''array[angle[4],1] a={angle[4]("0011")};
        int first=0; int last=3; angle[8] result=0.0;
        for angle[8] value in a {for angle[4] value in a {value[first:last] ^= "1111";}
            value[first:last] |= "0001"; result=value;}''',
        ('RESULT63', 'A1:0'), ['49', '3'])

    for op in ('&=', '|=', '^='):
        for declaration in ('int first=0; int stride=0; int last=2;',
                            'int first=0; int stride=1; int last=1;',
                            'int first=7; int stride=1; int last=9;'):
            prefix = 'angle[8] phase=0.0; ' + declaration
            body = 'phase[first:stride:last] ' + op + ' "101";'
            check_program(bra, prefix + 'if(false) {' + body + '}', ('PHASE31',), ['0'])
            check_program(bra, prefix + body, (), [], diagnostic='assertion failed in ASSERT')
        prefix = 'angle[8] phase=0.0; int first=0; int last=2; int zero=0; bit[3] rhs="101"; '
        body = 'phase[first:last] ' + op + ' (rhs << (1/zero));'
        check_program(bra, prefix + 'if(false) {' + body + '}', ('PHASE31',), ['0'])
        check_program(bra, prefix + body, (), [], diagnostic='integer division by zero')
        # An invalid destination is checked before the failing RHS.
        prefix = 'angle[8] phase=0.0; int first=-1; int stride=8; int last=7; int zero=0; bit[2] rhs="11"; '
        check_program(bra, prefix + 'phase[first:stride:last] ' + op + ' (rhs << (1/zero));', (), [],
                      diagnostic='assertion failed in ASSERT')

    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=pi; int first=3; int last=3;
        p(phase) q; phase[first:last] &= "0"; h q; bit result=measure q;''', '1')
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=pi; int first=3; int last=3;
        phase[first:last] &= "0"; p(phase) q; h q; bit result=measure q;''', '0')
    print('Runtime angle-range bitwise numerical checks passed')


if __name__ == '__main__':
    main()
