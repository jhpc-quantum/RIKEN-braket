#!/usr/bin/env python3
"""Execute mutable runtime signed iterators through bra (#826)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''int start=0; int total=0;
        for int i in [start:2] {total+=i; i=10; total+=i;}''', ('TOTAL31',), ['33'])
    check_program(bra, '''int start=0; int total=0;
        for int[8] i in [start:1] {i+=127; i+=1; total+=i;}''', ('TOTAL31',), ['-255'])
    check_program(bra, '''int a=1; int b=2; int total=0;
        for int i in {a,b} {total+=i; i=10; a=9; b=9; total+=i;}''',
        ('TOTAL31', 'A1', 'B1'), ['23', '9', '9'])
    check_program(bra, '''array[int,2] a={1,2}; int total=0;
        for int i in a {total+=i; i=10; a[1]=5; total+=i;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['26', '1', '5'])
    check_program(bra, '''array[int,3] a={1,2,3}; int first=1; int total=0;
        for int i in a[first:2] {total+=i; i=10; total+=i;}''', ('TOTAL31',), ['25'])
    check_program(bra, '''int start=0; int total=0;
        for int i in [start:2] {total+=i; i=10; continue; total+=100;}''', ('TOTAL31',), ['3'])
    check_program(bra, '''int a=1; int b=2; int total=0;
        for int i in {a,b} {total+=i; i=10; break;}''', ('TOTAL31',), ['1'])
    check_program(bra, '''int first=127; int last=128;
        for int[8] i in [first:last] {i=0;}''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''int start=0; int total=0;
        for int i in [start:2] {
            if (i == 0) {i=4;} else {i+=1;}
            for int j in [0:1] {i+=1;}
            total+=i;
            if (true) {int i=10; i+=1; total+=i;}
            total+=i;
        }''', ('TOTAL31',), ['63'])
    check_program(bra, '''int total=0;
        for int i in [0:1] {for int i in [0:1] {i+=5; total+=i;} total+=i;}''',
        ('TOTAL31',), ['23'])
    print('Mutable runtime iterator numerical checks passed')


if __name__ == '__main__':
    main()
