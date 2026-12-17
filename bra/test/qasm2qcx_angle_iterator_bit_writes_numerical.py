#!/usr/bin/env python3
"""Execute selected-bit writes to angle array iterators through bra (#846)."""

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

    for source in ('a', 'a[0:0]', 'a[first:0]'):
        for body, expected in (('value[0]="1";', 9), ('value[0:1]="11";', 11),
                               ('value[{0,2}]="11";', 13), ('value[index]="1";', 10),
                               ('value[{index,other}]="11";', 14),
                               ('value[0:1]|="11";', 11), ('value[0:1]^="11";', 11),
                               ('value[2:3]&="01";', 0), ('value[2:3]>>=1;', 4),
                               ('value[2:3]<<=1;', 0)):
            check_program(bra, '''array[angle[4],1] a={angle[4]("1000")}; angle[4] result=0.0;
                int first=0; int index=1; int other=2;
                for angle[4] value in ''' + source + ' {' + body + 'result=value;}',
                ('RESULT63', 'A1:0'), [str(expected), '8'])

    check_program(bra, '''array[angle[4],1] a={angle[4]("1001")}; angle[4] result=0.0;
        for angle[4] value in a {value[0:3]=value[3:-1:0]; result=value;}''',
        ('RESULT63', 'A1:0'), ['9', '9'])
    check_program(bra, '''array[angle[4],1] a={angle[4]("0011")}; angle[4] result=0.0;
        for angle[4] value in a {value[0:3]=value[3:-1:0]; result=value;}''',
        ('RESULT63', 'A1:0'), ['12', '3'])
    check_program(bra, '''array[angle[4],1] a={angle[4]("0001")}; angle[4] result=0.0;
        for angle[4] value in a {value[int(uint[1](value[0]))]="1"; result=value;}''',
        ('RESULT63', 'A1:0'), ['3', '1'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")};
        angle[4] total=0.0; int i=0;
        for angle[4] value in a {value[2]="1"; total+=value; i+=1;
            if(i==1) {a[1]=angle[4]("1000"); continue;} break;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['1', '1', '8'])
    check_program(bra, '''array[angle[4],1] a={angle[4]("0001")}; angle[8] result=0.0;
        for angle[8] value in a {for angle[4] value in a {value[1]="1";}
            value[0]="1"; result=value;}''', ('RESULT63', 'A1:0'), ['17', '1'])

    for body in ('value[index]="1";', 'value[{index,other}]="11";'):
        prefix = 'array[angle[4],1] a={0.0}; int index=4; int other=1; '
        check_program(bra, prefix + 'for angle[4] value in a {if(false) {' + body + '}}', (), [])
        check_program(bra, prefix + 'for angle[4] value in a {' + body + '}', (), [],
                      diagnostic='assertion failed in ASSERT')
    check_program(bra, '''array[angle[4],1] a={0.0}; int index=-1; int other=3;
        for angle[4] value in a {value[{index,other}]="11";}''', (), [],
        diagnostic='assertion failed in ASSERT')
    check_program(bra, '''array[angle[4],1] a={0.0}; int zero=0;
        for angle[4] value in a {value[0]<<=(1/zero);}''', (), [],
        diagnostic='integer division by zero')

    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi};
        for angle[4] value in a {p(value) q; value[3]="0";}
        h q; bit result=measure q;''', '1')
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi};
        for angle[4] value in a {value[3]="0"; p(value) q;}
        h q; bit result=measure q;''', '0')
    print('Angle iterator bit selection numerical checks passed')


if __name__ == '__main__':
    main()
