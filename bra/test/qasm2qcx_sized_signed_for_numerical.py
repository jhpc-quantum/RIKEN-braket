#!/usr/bin/env python3
"""Execute sized signed for iterators through bra (#822)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''int i=7; int total=0; int count=0;
        for int[8] i in {-128,0,127} {total+=i; count+=1;}
        for int[8] j in [3:-1:0] {if(j==2) {continue;} total+=j;}
        for int[1] k in {-1,0} {total+=k;}
        for int[8] x in [5:3] {total+=x;}''',
        ('I1', 'TOTAL31', 'COUNT31'), ['7', '2', '3'])
    check_program(bra, '''int start=125; int stop=127; int total=0; int[8] sum=0;
        for int[8] j in [start:stop] {total+=j; sum+=j;}
        int a=-128; int b=127; for int[8] k in {a,b} {total+=k;}''',
        ('TOTAL31', 'SUM7'), ['377', '122'])
    check_program(bra, '''int start=130; int stop=129; int result=7;
        for int[8] j in [start:stop] {result=j;}''', ('RESULT63',), ['7'])
    check_program(bra, '''int first=1; int second=128; int result=0;
        for int[8] j in {first,second} {result=j; break;}''', ('RESULT63',), ['1'])
    check_program(bra, '''uint[7] u=127; int[4] n=-8; int total=0;
        for int[8] j in {u,n} {total+=j;}''', ('TOTAL31',), ['119'])
    check_program(bra, '''bit[8] bits; int first=-128; int last=-128;
        for int[8] j in [first:last] {bits=bit[8](j);}
        uint[8] pattern=uint[8](bits);''', ('PATTERN127',), ['128'])
    check_program(bra, '''array[int[4],3] values={-8,2,7}; int total=0; int first=1;
        for int[8] j in values {total+=j;}
        for int[8] j in values[0:1] {total+=j;}
        for int[8] j in values[first:2] {total+=j;}''', ('TOTAL31',), ['4'])
    check_program(bra, '''array[int[8],2] values={1,2}; int total=0;
        for int[8] j in values {total+=j; values[1]=5;}''', ('TOTAL31',), ['6'])
    check_program(bra, '''int first=127; int last=128; int result=0;
        for int[8] j in [first:last] {result+=j;}''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''int first=1; int second=128;
        for int[8] j in {first,second} {}''', (), [], diagnostic='assertion failed in ASSERT')
    print('Sized signed iterator numerical checks passed')


if __name__ == '__main__':
    main()
