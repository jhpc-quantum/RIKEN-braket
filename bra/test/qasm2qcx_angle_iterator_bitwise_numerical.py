#!/usr/bin/env python3
"""Execute bitwise assignments on angle array iterators through bra (#842)."""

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

    for op, expected in (('&=', 0), ('|=', 15), ('^=', 15)):
        for source in ('a', 'a[0:0]', 'a[first:0]'):
            check_program(bra, '''array[angle[4],1] a={angle[4]("0111")};
                angle[8] mask=angle[8]("10000001"); angle[4] result=0.0; int first=0;
                for angle[4] value in ''' + source + ' {value ' + op + ''' mask; result=value;}''',
                ('RESULT63', 'A1:0'), [str(expected), '7'])

    check_program(bra, '''array[angle[4],2] a={angle[4]("0011"),angle[4]("0101")};
        angle[4] total=0.0;
        for angle[4] value in a {value ^= ~value; total += value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['14', '3', '5'])

    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")};
        angle[8] total=0.0;
        for angle[8] value in a {
            for angle[4] value in a {value |= angle[4]("0100"); total += value;}
            value ^= angle[4]("0011"); total += value;
        }''', ('TOTAL31', 'A1:0', 'A1:1'), ['144', '1', '2'])

    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")};
        angle[4] total=0.0; int i=0;
        for angle[4] value in a {value |= angle[4]("0100"); total += value;
            i += 1; if(i==1) {a[1]=angle[4]("1000"); continue;} break;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['1', '1', '8'])

    native = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    check_program(bra, '''array[angle[4],1] a={angle[4]("0001")}; angle result=0.0;
        for angle value in a {value |= angle[4]("0010"); result=value;}''',
        ('RESULT63', 'A1:0'), [str(3 << (native - 4)), '1'])

    for op in ('&=', '|=', '^='):
        body = 'value ' + op + ' angle[4](float(1 / zero));'
        prefix = 'array[angle[4],1] a={0.0}; int zero=0; '
        check_program(bra, prefix + 'for angle[4] value in a {if(false) {' + body + '}}', (), [])
        check_program(bra, prefix + 'for angle[4] value in a {' + body + '}', (), [],
                      diagnostic='integer division by zero')

    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi};
        for angle[4] value in a {p(value) q; value ^= angle[4]("1000");}
        h q; bit result=measure q;''', '1')
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi};
        for angle[4] value in a {value &= angle[4]("0111"); p(value) q;}
        h q; bit result=measure q;''', '0')
    print('Angle iterator bitwise numerical checks passed')


if __name__ == '__main__':
    main()
