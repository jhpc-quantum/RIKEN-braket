#!/usr/bin/env python3
"""Execute mutable complex array iterator assignments through bra (#832)."""

import argparse
import pathlib
import resource

from qasm2qcx_complex_array_numerical import check_complex_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_complex_program(bra, '''array[complex,2] a={1+1.0im,2+2.0im}; complex total=0;
        for complex value in a {total+=value; value=3+4.0im; total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), [9+11j, 1+1j, 2+2j])
    check_complex_program(bra, '''array[complex[float[32]],2] a={1+1.0im,2+2.0im}; complex total=0;
        for complex[float[64]] value in a {total+=value; value=3+4.0im; a[1]=5+6.0im; total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), [12+15j, 1+1j, 5+6j])
    check_complex_program(bra, '''array[complex,3] a={1+1.0im,2+2.0im,3+3.0im}; int first=1; complex total=0;
        for complex value in a[first:2] {total+=value; value=3+4.0im; total+=value;}''',
        ('TOTAL31',), [11+13j])
    check_complex_program(bra, '''int[8] value=7; array[complex,2] a={1.0im,2.0im}; complex total=0;
        for complex value in a {value=2+3.0im; total+=value;}''',
        ('TOTAL31', ':COMPLEX:VALUE31'), [4+6j, 7+0j])
    check_complex_program(bra, '''bit flag=1; array[complex,1] a={2.0im}; complex total=0;
        for complex value in a {value=flag; total+=value;}''', ('TOTAL31',), [1+0j])
    check_complex_program(bra, '''array[complex,1] a={2+2.0im}; complex total=0;
        for complex value in a {value+=1+1.0im; total+=value;}
        for complex value in a {value-=1+1.0im; total+=value;}
        for complex value in a {value*=1+1.0im; total+=value;}
        for complex value in a {value/=1+1.0im; total+=value;}''',
        ('TOTAL31', 'A1:0'), [6+8j, 2+2j])
    check_complex_program(bra, '''int[8] value=7; array[complex,1] a={1+1.0im}; complex total=0;
        for complex value in a {value+=value; value*=value; total+=value;}''',
        ('TOTAL31', ':COMPLEX:VALUE31', 'A1:0'), [8j, 7+0j, 1+1j])
    check_complex_program(bra, '''array[complex,1] a={1+1.0im}; complex total=0;
        for complex value in a {value+=1; value*=0.5; total+=value;}''',
        ('TOTAL31', 'A1:0'), [1+0.5j, 1+1j])
    check_complex_program(bra, '''array[complex,2] a={1+1.0im,2+2.0im}; complex total=0;
        for complex value in a {
            for complex value in a {value=3+4.0im; total+=value;}
            total+=value;
        }''', ('TOTAL31', 'A1:0', 'A1:1'), [15+19j, 1+1j, 2+2j])
    print('Mutable complex array iterator numerical checks passed')


if __name__ == '__main__':
    main()
