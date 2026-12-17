#!/usr/bin/env python3
"""Execute nested runtime range expressions into angle ranges (#856)."""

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

    prefix = '''angle[4] dst=0.0; angle[4] src=angle[4]("0011"); bit[4] bits="1010";
        int first=0; int last=3; int distance=1; '''
    for expression, expected in (('~src[first:last]', 12),
                                 ('src[first:last] & bits[first:last]', 2),
                                 ('src[first:last] | bits[first:last]', 11),
                                 ('src[first:last] ^ bits[first:last]', 9),
                                 ('src[first:last] << distance', 6),
                                 ('bits[first:last] >> distance', 5),
                                 ('rotl(src[first:last],distance)', 6),
                                 ('rotr(bits[first:last],distance)', 5),
                                 ('~(src[first:last] ^ rotl(bits[first:last],distance))', 9)):
        check_program(bra, prefix + f'dst[first:last]={expression};', ('DST7', 'SRC7'),
                      [str(expected), '3'])

    check_program(bra, '''angle[4] phase=angle[4]("0011"); int first=0; int last=3;
        int start=3; int stop=0; phase[first:last]=~phase[start:-1:stop];''', ('PHASE31',), ['3'])
    check_program(bra, '''array[angle[8],2] a={angle[8]("00000101"),angle[8]("10000000")};
        int dst=1; int src=0; int first=0; int last=2; a[dst][first:last]=~a[src][first:last];''',
        ('A1:0', 'A1:1'), ['5', '130'])
    for source in ('a', 'a[0:1]', 'a[from:1]'):
        check_program(bra, '''array[angle[4],2] a={angle[4]("0011"),angle[4]("0101")};
            int from=0; int first=0; int last=3; angle[4] total=0.0;
            for angle[4] value in ''' + source + ''' {value[first:last]=~value[first:last]; total+=value;}''',
            ('TOTAL31', 'A1:0', 'A1:1'), ['6', '3', '5'])

    check_program(bra, '''angle[4] phase=angle[4]("0011"); int first=0; int last=3; int i=0;
        while(i<2) {phase[first:last]=~phase[first:last]; i+=1;}''', ('PHASE31',), ['3'])
    check_program(bra, '''array[angle[4],1] a={angle[4]("0011")}; int first=0; int last=3;
        angle[8] result=0.0; for angle[8] value in a {
            for angle[4] value in a {value[first:last]=~value[first:last];}
            value[first:last]=~value[first:last]; result=value;}''', ('RESULT63', 'A1:0'), ['63', '3'])

    # A binary-node mismatch and a final destination mismatch are checked at runtime.
    prefix = ('angle[8] dst=0.0; angle[8] src=0.0; bit[8] bits="10110000"; '
              'int first=0; int last=2; int other=3; ')
    for body in ('dst[first:last]=src[first:last] ^ bits[first:other];',
                 'dst[first:last]=~bits[first:other];'):
        check_program(bra, prefix + 'if(false) {' + body + '}', ('DST7',), ['0'])
        check_program(bra, prefix + body, (), [], diagnostic='assertion failed in ASSERT')

    # Both source children execute independently; a failing child is not hidden
    # by a shorter destination or another child's length.
    prefix = ('angle[8] dst=0.0; bit[8] bits="10110000"; int first=0; int last=1; '
              'int longer=3; int zero=0; ')
    check_program(bra, prefix + 'dst[first:last]=bits[first:longer] ^ (bits[first:longer] << (1/zero));',
                  (), [], diagnostic='integer division by zero')
    # Destination validation precedes RHS domain checks.
    prefix = ('angle[8] dst=0.0; bit[8] bits="10110000"; int first=-1; int stride=8; '
              'int last=7; int zero=0; int sf=0; int sl=1; ')
    check_program(bra, prefix + 'dst[first:stride:last]=bits[sf:sl] << (1/zero);',
                  (), [], diagnostic='assertion failed in ASSERT')

    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=pi; bit[1] source="1";
        int first=3; int last=3; int bitindex=0; p(phase) q;
        phase[first:last]=~source[bitindex:bitindex]; h q; bit result=measure q;''', '1')
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=pi; bit[1] source="1";
        int first=3; int last=3; int bitindex=0;
        phase[first:last]=~source[bitindex:bitindex]; p(phase) q; h q; bit result=measure q;''', '0')
    print('Runtime expressions into angle ranges numerical checks passed')


if __name__ == '__main__':
    main()
