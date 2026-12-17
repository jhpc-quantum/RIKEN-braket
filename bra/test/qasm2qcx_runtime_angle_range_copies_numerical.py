#!/usr/bin/env python3
"""Execute direct runtime range copies into angle ranges (#854)."""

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

    cases = ((1, 1, 3, 0, 1, 2, 0x80, 0xb5),
             (6, -2, 2, 7, -2, 3, 0x81, 0xd2),
             (-4, 1, -2, 0, 2, 4, 0x03, 0x35),
             (0, 2, 4, -1, -1, -3, 0xff, 0x92),
             (1, 1, 2, -1, 8, 7, 0x00, 0x80))
    for df, ds, dl, sf, ss, sl, initial, source in cases:
        dest_positions = [p % 8 for p in range(df, dl + (1 if ds > 0 else -1), ds)]
        source_positions = [p % 8 for p in range(sf, sl + (1 if ss > 0 else -1), ss)]
        expected = initial
        for destination, position in zip(dest_positions, source_positions):
            expected = (expected & ~(1 << destination)) | (((source >> position) & 1) << destination)
        for declaration in (f'bit[8] src="{source:08b}";',
                            f'const bit[8] src="{source:08b}";',
                            f'angle[8] src=angle[8]("{source:08b}");',
                            f'const angle[8] src=angle[8]("{source:08b}");'):
            check_program(bra, f'''angle[8] dest=angle[8]("{initial:08b}"); {declaration}
                int df={df}; int ds={ds}; int dl={dl}; int sf={sf}; int ss={ss}; int sl={sl};
                dest[df:ds:dl]=src[sf:ss:sl];''', ('DEST15',), [str(expected)])

    check_program(bra, '''angle[4] phase=angle[4]("0011");
        int first=0; int last=3; int start=3; int stop=0;
        phase[first:last]=phase[start:-1:stop];''', ('PHASE31',), ['12'])
    check_program(bra, '''array[angle[8],2] a={angle[8]("00000101"),angle[8]("10000000")};
        int dst=1; int src=0; int first=0; int last=2;
        a[dst][first:last]=a[src][first:last];''', ('A1:0', 'A1:1'), ['5', '133'])

    for source in ('a', 'a[0:1]', 'a[from:1]'):
        check_program(bra, '''array[angle[4],2] a={angle[4]("0011"),angle[4]("0101")};
            int from=0; int first=0; int last=3; int start=3; int stop=0; angle[4] total=0.0;
            for angle[4] value in ''' + source + ''' {value[first:last]=value[start:-1:stop]; total+=value;}''',
            ('TOTAL31', 'A1:0', 'A1:1'), ['6', '3', '5'])

    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")};
        bit[4] src="0100"; int first=0; int last=3; int visits=0; angle[4] total=0.0;
        for angle[4] value in a {value[first:last]=src[first:last]; total+=value; visits+=1;
            if(visits==1) {a[1]=angle[4]("1000"); continue;} break;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['8', '1', '8'])

    check_program(bra, '''array[angle[4],1] a={angle[4]("0011")};
        int first=0; int last=3; int start=3; int stop=0; angle[8] result=0.0;
        for angle[8] value in a {
            for angle[4] value in a {value[first:last]=value[start:-1:stop];}
            value[first:last]=value[start:-1:stop]; result=value;}''',
        ('RESULT63', 'A1:0'), ['48', '3'])

    for source in ('bits', 'phase'):
        prefix = ('angle[8] phase=0.0; bit[8] bits="10110000"; '
                  'int first=0; int last=2; int sf=0; int sl=3; ')
        body = f'phase[first:last]={source}[sf:sl];'
        check_program(bra, prefix + 'if(false) {' + body + '}', ('PHASE31',), ['0'])
        check_program(bra, prefix + body, (), [], diagnostic='assertion failed in ASSERT')
        prefix = ('angle[8] phase=0.0; bit[8] bits="10110000"; '
                  'int first=0; int last=2; int sf=7; int sl=9; ')
        check_program(bra, prefix + body, (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''angle[8] phase=0.0; bit[8] bits="10110000"; int zero=0;
        int first=-1; int last=7; int stride=8; int sf=1; int sl=3;
        phase[first:stride:last]=bits[sf:(1/zero):sl];''', (), [],
        diagnostic='assertion failed in ASSERT')
    check_program(bra, '''array[angle[8],1] a={0.0}; bit[8] bits="00000000";
        int element=1; int first=0; int last=2; a[element][first:last]=bits[first:last];''',
        (), [], diagnostic='assertion failed in ASSERT')

    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=pi; bit[1] zero="0";
        int first=3; int last=3; int source=0; p(phase) q;
        phase[first:last]=zero[source:source]; h q; bit result=measure q;''', '1')
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=pi; bit[1] zero="0";
        int first=3; int last=3; int source=0;
        phase[first:last]=zero[source:source]; p(phase) q; h q; bit result=measure q;''', '0')
    print('Runtime range copies into angle ranges numerical checks passed')


if __name__ == '__main__':
    main()
