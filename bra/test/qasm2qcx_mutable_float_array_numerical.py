#!/usr/bin/env python3
"""Execute mutable float array iterator assignments through bra (#830)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''array[float,2] a={0.25,0.5}; float total=0;
        for float value in a {total+=value; value=1.5; total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['3.75', '0.25', '0.5'])
    check_program(bra, '''array[float[32],2] a={0.25,0.5}; float total=0;
        for float[64] value in a {total+=value; value=1.5; a[1]=0.75; total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['4', '0.25', '0.75'])
    check_program(bra, '''array[float,3] a={0.25,0.5,0.75}; int first=1; float total=0;
        for float value in a[first:2] {total+=value; value=1.5; total+=value;}''',
        ('TOTAL31',), ['4.25'])
    check_program(bra, '''int[8] value=7; array[float,2] a={0.25,0.5}; float total=0;
        for float value in a {value=2.5; total+=value;}''',
        ('TOTAL31', 'VALUE31'), ['5', '7'])
    check_program(bra, '''array[float,1] a={2}; float total=0;
        for float value in a {value+=0.5; total+=value;}
        for float value in a {value-=0.5; total+=value;}
        for float value in a {value*=0.5; total+=value;}
        for float value in a {value/=0.5; total+=value;}''',
        ('TOTAL31', 'A1:0'), ['9', '2'])
    check_program(bra, '''int[8] value=7; array[float,2] a={0.5,1}; float total=0;
        for float value in a {value+=value; value*=value; total+=value;}''',
        ('TOTAL31', 'VALUE31', 'A1:0', 'A1:1'), ['5', '7', '0.5', '1'])
    check_program(bra, '''array[float,2] a={0.5,1}; float total=0;
        for float value in a {
            for float value in a {value=2.5; total+=value;}
            total+=value;
        }''', ('TOTAL31', 'A1:0', 'A1:1'), ['11.5', '0.5', '1'])
    print('Mutable float array iterator numerical checks passed')


if __name__ == '__main__':
    main()
