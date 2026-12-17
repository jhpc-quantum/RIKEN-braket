#!/usr/bin/env python3
"""Execute angle array iterator shift assignments through bra (#844)."""

import argparse
import pathlib
import resource

from qasm2qcx_mutable_angle_array_numerical import check_gate_program
from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    for source in ('a', 'a[0:0]', 'a[first:0]'):
        for op in ('<<=', '>>='):
            for count in (0, 1, 4, 5):
                expected = ((9 << count) & 15 if op == '<<=' else 9 >> count) if count < 4 else 0
                check_program(bra, '''array[angle[4],1] a={angle[4]("1001")};
                    angle[4] result=0.0; int first=0; int count=''' + str(count) + ''';
                    for angle[4] value in ''' + source + ' {value ' + op + ''' count; result=value;}''',
                    ('RESULT63', 'A1:0'), [str(expected), '9'])

    for op in ('<<=', '>>='):
        check_program(bra, '''array[angle[4],1] a={angle[4]("0010")}; angle[4] result=0.0;
            for angle[4] value in a {value ''' + op + ''' uint[4](bit[4](value)); result=value;}''',
            ('RESULT63', 'A1:0'), ['8' if op == '<<=' else '0', '2'])
        prefix = 'array[angle[4],1] a={angle[4]("1001")}; int count=-1; '
        body = 'value ' + op + ' count;'
        check_program(bra, prefix + 'for angle[4] value in a {if(false) {' + body + '}}', ('A1:0',), ['9'])
        check_program(bra, prefix + 'for angle[4] value in a {' + body + '}', (), [],
                      diagnostic='assertion failed in ASSERT')
        prefix = 'array[angle[4],1] a={0.0}; int zero=0; '
        body = 'value ' + op + ' (1 / zero);'
        check_program(bra, prefix + 'for angle[4] value in a {if(false) {' + body + '}}', (), [])
        check_program(bra, prefix + 'for angle[4] value in a {' + body + '}', (), [],
                      diagnostic='integer division by zero')
        check_program(bra, '''array[angle[4],1] a={angle[4]("1001")};
            uint count=uint(-1); angle[4] result=0.0;
            for angle[4] value in a {value ''' + op + ''' count; result=value;}''',
            ('RESULT63', 'A1:0'), ['0', '9'])

    native = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    check_program(bra, '''array[angle[4],1] a={angle[4]("1001")}; angle result=0.0;
        for angle value in a {value >>= 1; result=value;}''',
        ('RESULT63', 'A1:0'), [str((9 << (native - 4)) >> 1), '9'])

    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")};
        angle[4] total=0.0; int i=0;
        for angle[4] value in a {value <<= 1; total += value;
            i += 1; if(i==1) {a[1]=angle[4]("0011"); continue;} break;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['8', '1', '3'])

    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")};
        angle[8] total=0.0;
        for angle[8] value in a {
            for angle[4] value in a {value <<= 1; total += value;}
            value >>= 1; total += value;
        }''', ('TOTAL31', 'A1:0', 'A1:1'), ['216', '1', '2'])

    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi};
        for angle[4] value in a {p(value) q; value <<= 1;}
        h q; bit result=measure q;''', '1')
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi};
        for angle[4] value in a {value <<= 1; p(value) q;}
        h q; bit result=measure q;''', '0')
    print('Angle iterator shift numerical checks passed')


if __name__ == '__main__':
    main()
