#!/usr/bin/env python3
"""Execute runtime RHS compounds on runtime angle selections (#866)."""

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

    cases = (('[i]', (0,), 3, 1, 3, 0x80, 0xb5),
             ('[{i,j}]', (0, 4), 7, -2, 5, 0x81, 0xd2),
             ('[{i,j}]', (-1, 1), -4, 1, -3, 0x03, 0x35),
             ('[{i,j,k}]', (6, 4, 2), 0, 2, 4, 0xff, 0x92),
             ('[{i,j}]', (1, 2), -1, 8, 7, 0x00, 0x80))
    for target, destinations, sf, ss, sl, initial, source in cases:
        sources = [p % 8 for p in range(sf, sl + (1 if ss > 0 else -1), ss)]
        indices = list(destinations) + [0] * (3 - len(destinations))
        for op in ('&=', '|=', '^='):
            for complement in (False, True):
                expected = initial
                for raw_destination, position in zip(destinations, sources):
                    destination = raw_destination % 8
                    old = (initial >> destination) & 1
                    incoming = ((source >> position) & 1) ^ int(complement)
                    bit = old & incoming if op == '&=' else old | incoming if op == '|=' else old ^ incoming
                    expected = (expected & ~(1 << destination)) | (bit << destination)
                declaration = (f'bit[8] src="{source:08b}";' if complement
                               else f'angle[8] src=angle[8]("{source:08b}");')
                expression = ('~' if complement else '') + 'src[sf:ss:sl]'
                check_program(bra, f'''angle[8] dst=angle[8]("{initial:08b}"); {declaration}
                    int i={indices[0]}; int j={indices[1]}; int k={indices[2]};
                    int sf={sf}; int ss={ss}; int sl={sl}; dst{target} {op} {expression};''',
                    ('DST7',), [str(expected)])

    check_program(bra, '''angle[4] phase=angle[4]("0011"); int i=0; int j=3; int first=0; int last=1;
        phase[{i,j}] ^= ~phase[first:last];''', ('PHASE31',), ['3'])
    check_program(bra, '''array[angle[8],2] a={angle[8]("00000101"),angle[8]("10000000")};
        int dst=1; int src=0; int i=0; int j=1; int k=2; int first=0; int last=2;
        a[dst][{i,j,k}] |= ~a[src][first:last];''', ('A1:0', 'A1:1'), ['5', '130'])
    check_program(bra, '''angle[4] dst=angle[4]("0011"); angle[4] src=angle[4]("0011"); bit[4] bits="1010";
        int i=0; int j=1; int k=2; int l=3; int first=0; int last=3;
        dst[{i,j,k,l}] ^= ~(src[first:last] ^ rotl(bits[first:last],1));''', ('DST7',), ['10'])
    check_program(bra, '''angle[4] dst=0.0; const bit[4] bits="1010";
        int i=0; int j=1; int k=2; int l=3; int first=0; int last=3;
        dst[{i,j,k,l}] |= bits[first:last];''', ('DST7',), ['10'])

    for source in ('a', 'a[0:1]', 'a[from:1]'):
        check_program(bra, '''array[angle[4],2] a={angle[4]("0011"),angle[4]("0101")};
            int from=0; int i=0; int j=1; int k=2; int l=3; int first=0; int last=3; angle[4] total=0.0;
            for angle[4] value in ''' + source + ''' {value[{i,j,k,l}] ^= ~value[first:last]; total+=value;}''',
            ('TOTAL31', 'A1:0', 'A1:1'), ['14', '3', '5'])
    check_program(bra, '''angle[4] phase=angle[4]("0011"); int i=0; int j=1; int first=0; int last=1; int n=0;
        while(n<2) {phase[{i,j}] ^= ~phase[first:last]; n+=1;}''', ('PHASE31',), ['3'])
    check_program(bra, '''array[angle[4],1] a={angle[4]("0011")}; int i=0; int j=1; int first=0; int last=1;
        angle[8] result=0.0; for angle[8] value in a {
            for angle[4] value in a {value[{i,j}] ^= ~value[first:last];}
            value[{i,j}] |= ~value[first:last]; result=value;}''', ('RESULT63', 'A1:0'), ['51', '3'])

    for op in ('&=', '|=', '^='):
        for declaration in ('int i=8; int j=1;', 'int i=-1; int j=7;'):
            prefix = ('angle[8] dst=0.0; bit[8] bits="10110000"; int zero=0; '
                      'int first=0; int last=1; ' + declaration)
            body = f'dst[{{i,j}}] {op} (bits[first:last] << (1/zero));'
            check_program(bra, prefix + 'if(false) {' + body + '}', ('DST7',), ['0'])
            check_program(bra, prefix + body, (), [], diagnostic='assertion failed in ASSERT')
        prefix = ('angle[8] dst=0.0; angle[8] src=0.0; bit[8] bits="10110000"; '
                  'int i=0; int j=1; int first=0; int last=1; int other=2; ')
        for rhs in ('src[first:last] ^ bits[first:other]', '~bits[first:other]'):
            body = f'dst[{{i,j}}] {op} {rhs};'
            check_program(bra, prefix + 'if(false) {' + body + '}', ('DST7',), ['0'])
            check_program(bra, prefix + body, (), [], diagnostic='assertion failed in ASSERT')
        prefix = ('angle[8] dst=0.0; bit[8] bits="10110000"; int i=0; int j=1; '
                  'int first=0; int longer=3; int zero=0; ')
        check_program(bra, prefix + f'dst[{{i,j}}] {op} (bits[first:longer] ^ '
                      '(bits[first:longer] << (1/zero)));', (), [], diagnostic='integer division by zero')

    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=pi; bit[1] mask="0"; int i=3; int s=0;
        p(phase) q; phase[i] &= mask[s:s]; h q; bit result=measure q;''', '1')
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=pi; bit[1] mask="0"; int i=3; int s=0;
        phase[i] &= mask[s:s]; p(phase) q; h q; bit result=measure q;''', '0')
    print('Runtime angle selection runtime RHS compounds numerical checks passed')


if __name__ == '__main__':
    main()
