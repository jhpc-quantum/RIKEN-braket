#!/usr/bin/env python3
"""Execute UINT scaling of angle array iterators through bra (#840)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx
from qasm2qcx_mutable_angle_array_numerical import check_gate_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''array[angle[4],2] a={angle[4]("1111"),angle[4]("0111")};
        uint[4] factor=2; angle[4] total=0.0;
        for angle[4] value in a {value*=factor; total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['12', '15', '7'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("1111"),angle[4]("0111")};
        uint[4] factor=2; angle[4] total=0.0;
        for angle[4] value in a {value/=factor; total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['10', '15', '7'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0011"),angle[4]("0100")}; angle[4] total=0.0;
        for angle[4] value in a {value*=uint[4](bit[4](value)); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['9', '3', '4'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0011"),angle[4]("0100")}; angle[4] total=0.0;
        for angle[4] value in a {value/=uint[4](bit[4](value)); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['2', '3', '4'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0111"),angle[4]("0101")};
        array[uint[4],2] factors={2,3}; int i=0; angle[4] total=0.0;
        for angle[4] value in a {value*=factors[i]; i+=1; total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['13', '7', '5'])
    check_program(bra, '''array[angle[4],1] a={angle[4]("0111")}; angle[4] result=angle[4]("0011");
        uint[4] zero=0; for angle[4] value in a {if(false) {value/=zero;} continue; value/=uint[4](0);}
        for int i in [1:0] {for angle[4] value in a {value/=zero;}}''',
        ('RESULT63', 'A1:0'), ['3', '7'])
    for divisor in ('zero', 'uint[4](0)'):
        check_program(bra, '''array[angle[4],1] a={angle[4]("0111")}; uint[4] zero=0;
            for angle[4] value in a {value/=''' + divisor + ';}',
            (), [], diagnostic='integer division by zero in LET')
    native_width = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    for operator, expected in (('*=', 14 << (native_width - 4)),
                               ('/=', (15 << (native_width - 4)) // 2)):
        check_program(bra, '''array[angle[4],1] a={angle[4]("1111")}; uint factor=2; angle total=0.0;
            for angle value in a {value''' + operator + '''factor; total=value;}''',
            ('TOTAL31', 'A1:0'), [str(expected), '15'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")}; angle[8] total=0.0;
        for angle[8] value in a {
            for angle[4] value in a {value*=uint[4](2); total+=value;}
            value/=uint[8](2); total+=value;
        }''', ('TOTAL31', 'A1:0', 'A1:1'), ['216', '1', '2'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0011"),angle[4]("0100")};
        array[uint[4],2] factors={2,3}; int i=0; angle[4] total=0.0;
        for angle[4] value in a {value*=factors[i]; i+=1; a[1]=angle[4]("0101"); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['5', '3', '5'])
    check_program(bra, '''array[angle[4],3] a={angle[4]("0010"),angle[4]("0100"),angle[4]("0110")};
        int i=0; angle[4] total=0.0; for angle[4] value in a {
            i+=1; if(i==2) {continue;} value/=uint[4](2); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1', 'A1:2'), ['4', '2', '4', '6'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")}; angle[4] total=0.0;
        for angle[4] value in a {value*=uint[4](2); total+=value;
            if(value==angle[4]("0100")) {break;}}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['6', '1', '2'])
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi};
        for angle[4] value in a {p(value) q; value*=uint[4](2);} h q; bit result=measure q;''', '1')
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi};
        for angle[4] value in a {value*=uint[4](2); p(value) q;} h q; bit result=measure q;''', '0')
    print('Angle iterator scaling numerical checks passed')


if __name__ == '__main__':
    main()
