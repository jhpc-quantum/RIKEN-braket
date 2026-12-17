#!/usr/bin/env python3
"""Execute additive angle iterator assignments through bra (#838)."""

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
    check_program(bra, '''array[angle[4],2] a={angle[4]("0000"),angle[4]("0001")};
        angle[8] fine=angle[8]("00000001"); angle[4] total=0.0;
        for angle[4] value in a {value-=fine; total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['15', '0', '1'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("1111"),angle[4]("0001")};
        angle[8] step=angle[8]("00010000"); angle[4] total=0.0;
        for angle[4] value in a {value+=step; total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['2', '15', '1'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0011"),angle[4]("0101")}; angle[4] total=0.0;
        for angle[4] value in a {value+=value; total+=value; value-=value; total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['0', '3', '5'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")};
        angle[8] fine=angle[8]("00110000"); angle[4] total=0.0;
        for angle[4] value in a {value+=fine-angle[8](value); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['6', '1', '2'])
    native_width = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    check_program(bra, '''array[angle[4],1] a={0.0}; angle total=0.0;
        for angle value in a {value-=angle[4]("0001"); total=value;}''',
        ('TOTAL31', 'A1:0'), [str(15 << (native_width - 4)), '0'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")}; angle[8] total=0.0;
        for angle[8] value in a {
            for angle[4] value in a {value+=angle[8]("00010000"); total+=value;}
            total+=value;
        }''', ('TOTAL31', 'A1:0', 'A1:1'), ['208', '1', '2'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")}; angle[4] total=0.0;
        for angle[4] value in a {total+=value; value+=angle[4]("0001");
            a[1]=angle[4]("0100"); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['12', '1', '4'])
    check_program(bra, '''array[angle[4],3] a={angle[4]("0001"),angle[4]("0010"),angle[4]("0011")};
        angle[4] total=0.0; for angle[4] value in a {
            if(value==angle[4]("0010")) {value-=angle[4]("0001"); continue;}
            value+=angle[4]("0001"); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1', 'A1:2'), ['6', '1', '2', '3'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")}; angle[4] total=0.0;
        for angle[4] value in a {value+=angle[4]("0001"); total+=value;
            if(value==angle[4]("0011")) {break;}}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['5', '1', '2'])
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi};
        for angle[4] value in a {p(value) q; value+=angle[4]("0100");} h q; bit result=measure q;''', '1')
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi};
        for angle[4] value in a {value+=angle[4]("0100"); p(value) q;} h q; bit result=measure q;''', '0')
    print('Additive angle iterator numerical checks passed')


if __name__ == '__main__':
    main()
