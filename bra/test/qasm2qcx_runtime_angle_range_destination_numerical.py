#!/usr/bin/env python3
"""Execute plain runtime angle-range destination assignments (#848)."""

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

    # Reference bit placement uses selection order: RHS bit zero goes first.
    for start, step, stop, original, rhs in ((1, 1, 3, 0x80, 5),
                                              (6, -2, 2, 0x81, 6),
                                              (-4, 1, -2, 0x03, 5),
                                              (0, 2, 4, 0xff, 2),
                                              (7, -3, 1, 0x40, 1)):
        positions = list(range(start, stop + (1 if step > 0 else -1), step))
        expected = original
        for offset, raw_index in enumerate(positions):
            index = raw_index % 8
            expected = (expected & ~(1 << index)) | (((rhs >> offset) & 1) << index)
        check_program(bra, f'''angle[8] phase=angle[8]("{original:08b}");
            int first={start}; int stride={step}; int last={stop}; bit[3] rhs="{rhs:03b}";
            phase[first:stride:last]=rhs;''', ('PHASE31',), [str(expected)])

    check_program(bra, '''angle[4] phase=angle[4]("0011"); int first=0; int last=3;
        phase[first:last]=phase[3:-1:0];''', ('PHASE31',), ['12'])
    check_program(bra, '''array[angle[8],2] a={angle[8]("00000001"),angle[8]("10000000")};
        int element=1; int first=0; int last=2; bit[3] bits="101";
        a[element][first:last]=~bits;''', ('A1:0', 'A1:1'), ['1', '130'])

    for source in ('a', 'a[0:1]', 'a[from:1]'):
        check_program(bra, '''array[angle[4],2] a={angle[4]("0011"),angle[4]("0101")};
            int from=0; int first=0; int last=3; angle[4] result=0.0;
            for angle[4] value in ''' + source + ''' {value[first:last]=value[3:-1:0]; result+=value;}''',
            ('RESULT63', 'A1:0', 'A1:1'), ['6', '3', '5'])

    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")};
        int first=0; int last=3; int visits=0; angle[4] total=0.0;
        for angle[4] value in a {value[first:last]="0100"; total+=value; visits+=1;
            if(visits==1) {a[1]=angle[4]("1000"); continue;} break;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['8', '1', '8'])

    # Bound and size checks are executed only on reached assignments.
    for declaration in ('int first=0; int stride=0; int last=2;',
                        'int first=0; int stride=1; int last=1;',
                        'int first=0; int stride=1; int last=3;',
                        'int first=7; int stride=1; int last=9;'):
        prefix = 'angle[8] phase=0.0; ' + declaration
        assignment = 'phase[first:stride:last]="101";'
        check_program(bra, prefix + 'if(false) {' + assignment + '}', ('PHASE31',), ['0'])
        check_program(bra, prefix + assignment, (), [], diagnostic='assertion failed in ASSERT')

    check_program(bra, '''array[angle[8],1] a={0.0}; int element=1; int first=0; int last=2;
        a[element][first:last]="101";''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''angle[8] phase=0.0; int first=-1; int stride=8; int last=7;
        phase[first:stride:last]="11";''', (), [], diagnostic='assertion failed in ASSERT')
    prefix = 'angle[8] phase=0.0; int first=0; int last=2; int zero=0; bit[3] rhs="101"; '
    body = 'phase[first:last]=rhs << (1/zero);'
    check_program(bra, prefix + 'if(false) {' + body + '}', ('PHASE31',), ['0'])
    check_program(bra, prefix + body, (), [], diagnostic='integer division by zero')

    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=angle[4]("1000"); int first=3; int last=3;
        p(phase) q; phase[first:last]="0"; h q; bit result=measure q;''', '1')
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi}; angle[4] phase=angle[4]("1000"); int first=3; int last=3;
        phase[first:last]="0"; p(phase) q; h q; bit result=measure q;''', '0')
    print('Runtime angle-range destination numerical checks passed')


if __name__ == '__main__':
    main()
