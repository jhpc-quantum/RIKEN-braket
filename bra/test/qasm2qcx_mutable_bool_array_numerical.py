#!/usr/bin/env python3
"""Execute mutable Boolean array iterator assignments through bra (#834)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''array[bool,2] a={true,false}; int count=0;
        for bool value in a {count+=int(value); value=!value; count+=2*int(value);}''',
        ('COUNT31', 'A1:0', 'A1:1'), ['3', '1', '0'])
    check_program(bra, '''array[bool,2] a={true,false}; int count=0;
        for bool value in a {count+=int(value); value=false; a[1]=true; count+=int(value);}''',
        ('COUNT31', 'A1:0', 'A1:1'), ['2', '1', '1'])
    check_program(bra, '''array[bool,3] a={true,false,true}; int first=1; int count=0;
        for bool value in a[first:2] {value=!value; count+=int(value);}''',
        ('COUNT31', 'A1:0', 'A1:1', 'A1:2'), ['1', '1', '0', '1'])
    check_program(bra, '''int[8] value=7; array[bool,2] a={true,false}; int count=0;
        for bool value in a {value=true; count+=int(value);}''',
        ('COUNT31', 'VALUE31'), ['2', '7'])
    check_program(bra, '''array[bool,2] a={true,false}; int zero=0; int count=0;
        for bool value in a {value=false && bool(1/zero); count+=int(value);
            value=true || bool(1/zero); count+=int(value);}''', ('COUNT31',), ['2'])
    check_program(bra, '''array[bool,2] a={true,false}; int count=0;
        for bool value in a {
            for bool value in a {value=!value; count+=int(value);}
            count+=int(value);
        }''', ('COUNT31', 'A1:0', 'A1:1'), ['3', '1', '0'])
    check_program(bra, '''array[bool,3] a={true,false,true}; int count=0;
        for bool value in a {value=!value; if(value) {continue;} count+=1;}''',
        ('COUNT31', 'A1:0', 'A1:1', 'A1:2'), ['2', '1', '0', '1'])
    check_program(bra, '''array[bool,2] a={true,false}; int count=0;
        for bool value in a {value=!value; if(!value) {break;} count+=1;}''',
        ('COUNT31', 'A1:0', 'A1:1'), ['0', '1', '0'])
    check_program(bra, '''array[bool,3] a={true,false,true}; int count=0;
        for bool value in a {while(value) {value=false; count+=1;}}''',
        ('COUNT31', 'A1:0', 'A1:1', 'A1:2'), ['2', '1', '0', '1'])
    print('Mutable Boolean array iterator numerical checks passed')


if __name__ == '__main__':
    main()
