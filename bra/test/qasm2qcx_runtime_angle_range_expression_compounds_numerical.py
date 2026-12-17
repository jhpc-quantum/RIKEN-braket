#!/usr/bin/env python3
"""Execute runtime expression compounds on angle ranges (#858)."""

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

    # Both ranges are captured in their own selection order.
    cases = ((1, 1, 3, 0, 1, 2, 0x8c, 0xb5),
             (6, -2, 2, 7, -2, 3, 0xb1, 0xd2),
             (-4, 1, -2, 0, 2, 4, 0x53, 0x35),
             (0, 2, 4, -1, -1, -3, 0xff, 0x92))
    for df, ds, dl, sf, ss, sl, initial, source in cases:
        destinations = [p % 8 for p in range(df, dl + (1 if ds > 0 else -1), ds)]
        sources = [p % 8 for p in range(sf, sl + (1 if ss > 0 else -1), ss)]
        for op in ('&=', '|=', '^='):
            for complement in (False, True):
                expected = initial
                for destination, position in zip(destinations, sources):
                    old = (initial >> destination) & 1
                    incoming = ((source >> position) & 1) ^ int(complement)
                    bit = old & incoming if op == '&=' else old | incoming if op == '|=' else old ^ incoming
                    expected = (expected & ~(1 << destination)) | (bit << destination)
                rhs = ('~' if complement else '') + 'src[sf:ss:sl]'
                check_program(bra, f'''angle[8] dst=angle[8]("{initial:08b}");
                    bit[8] src="{source:08b}"; int df={df}; int ds={ds}; int dl={dl};
                    int sf={sf}; int ss={ss}; int sl={sl}; dst[df:ds:dl] {op} {rhs};''',
                    ('DST7',), [str(expected)])

    for op, expected in (('&=', 0), ('|=', 15), ('^=', 15)):
        check_program(bra, '''angle[4] phase=angle[4]("0011");
            int first=0; int last=3; int start=3; int stop=0;
            phase[first:last] ''' + op + ''' phase[start:-1:stop];''', ('PHASE31',), [str(expected)])
    check_program(bra, '''array[angle[8],2] a={angle[8]("00000101"),angle[8]("10000000")};
        int dst=1; int src=0; int first=0; int last=2;
        a[dst][first:last] |= ~a[src][first:last];''', ('A1:0', 'A1:1'), ['5', '130'])
    check_program(bra, '''angle[4] dst=angle[4]("0011"); angle[4] src=angle[4]("0011");
        bit[4] bits="1010"; int first=0; int last=3;
        dst[first:last] ^= ~(src[first:last] ^ rotl(bits[first:last],1));''', ('DST7',), ['10'])

    for source in ('a', 'a[0:1]', 'a[from:1]'):
        check_program(bra, '''array[angle[4],2] a={angle[4]("0011"),angle[4]("0101")};
            int from=0; int first=0; int last=3; angle[4] total=0.0;
            for angle[4] value in ''' + source + ''' {value[first:last] ^= ~value[first:last]; total+=value;}''',
            ('TOTAL31', 'A1:0', 'A1:1'), ['14', '3', '5'])

    check_program(bra, '''angle[4] phase=angle[4]("0011"); int first=0; int last=3; int i=0;
        while(i<2) {phase[first:last] ^= ~phase[first:last]; i+=1;}''', ('PHASE31',), ['15'])
    check_program(bra, '''array[angle[4],1] a={angle[4]("0011")}; int first=0; int last=3;
        angle[8] result=0.0; for angle[8] value in a {
            for angle[4] value in a {value[first:last] ^= ~value[first:last];}
            value[first:last] |= ~value[first:last]; result=value;}''', ('RESULT63', 'A1:0'), ['63', '3'])

    for op in ('&=', '|=', '^='):
        prefix = ('angle[8] dst=0.0; angle[8] src=0.0; bit[8] bits="10110000"; '
                  'int first=0; int last=2; int other=3; ')
        for rhs in ('src[first:last] ^ bits[first:other]', '~bits[first:other]'):
            body = f'dst[first:last] {op} {rhs};'
            check_program(bra, prefix + 'if(false) {' + body + '}', ('DST7',), ['0'])
            check_program(bra, prefix + body, (), [], diagnostic='assertion failed in ASSERT')
        prefix = ('angle[8] dst=0.0; bit[8] bits="10110000"; int first=-1; int stride=8; '
                  'int last=7; int zero=0; int sf=0; int sl=1; ')
        check_program(bra, prefix + f'dst[first:stride:last] {op} (bits[sf:sl] << (1/zero));',
                      (), [], diagnostic='assertion failed in ASSERT')
        prefix = ('angle[8] dst=0.0; bit[8] bits="10110000"; int first=0; int last=1; '
                  'int longer=3; int zero=0; ')
        check_program(bra, prefix + f'dst[first:last] {op} (bits[first:longer] ^ '
                      '(bits[first:longer] << (1/zero)));', (), [], diagnostic='integer division by zero')

    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=pi; bit[1] mask="0";
        int first=3; int last=3; int i=0; p(phase) q;
        phase[first:last] &= mask[i:i]; h q; bit result=measure q;''', '1')
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=pi; bit[1] mask="0";
        int first=3; int last=3; int i=0;
        phase[first:last] &= mask[i:i]; p(phase) q; h q; bit result=measure q;''', '0')
    print('Runtime expression compounds on angle ranges numerical checks passed')


if __name__ == '__main__':
    main()
