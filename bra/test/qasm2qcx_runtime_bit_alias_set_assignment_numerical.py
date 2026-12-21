#!/usr/bin/env python3
"""Characterize runtime bit index-set assignment before alias support (#880)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    # Reverse the end bits of the source. Both RHS bits must be read before
    # either destination is written.
    check_program(bra, '''bit[4] bits="1000"; int i=0; int j=3;
        bits[{i,j}]=bits[{j,i}];''', ('BITS15:0', 'BITS15:3'), ['1', '0'])
    # Equal destinations after negative-index normalization fail before an
    # invalid RHS index can be evaluated.
    check_program(bra, '''bit[4] bits="1010"; int i=3; int j=-1; int bad=4;
        bits[{i,j}]=bits[{bad,0}];''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1010"; int zero=0;
        if(false) {bits[{1/zero,0}]=bits[{1/zero,0}];}''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['0', '1', '0', '1'])
    # Alias positions are reordered and can repeat in the alias. Destination
    # distinctness is checked after mapping to the original register.
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,1,0}]; int i=0; int j=-1;
        a[{i,j}]=bits[{0,3}];''', ('BITS15:0', 'BITS15:3'), ['1', '0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,1,3}]; int i=0; int j=2;
        a[{i,j}]="10";''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,1,3}]; int i=0; int j=2; int zero=0;
        a[{i,j}]=bits[{1/zero,0}];''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,1,3}]; uint i=1;
        a[{i,0}]="01";''', ('BITS15:1', 'BITS15:3'), ['1', '0'])
    check_program(bra, '''bit[1] bits="0"; let a=bits; int i=-1;
        a[{i}]="1";''', ('BITS15',), ['1'])
    check_program(bra, '''bit[4] bits="0000"; int last=1;
        for int i in [0:last] {let a=bits[{3,1}]; a[{i}]="1";}''',
        ('BITS15:1', 'BITS15:3'), ['1', '1'])
    check_program(bra, '''bit[4] bits="0000"; let first=bits[{3,1,0}];
        let a=first[{2,0}]; for int bits in [0:0] {a[{bits,1}]="01";}''',
        ('BITS15:0', 'BITS15:3'), ['1', '0'])
    check_program(bra, '''bit[4] bits="1000"; let a=bits[{3,0}]; int i=0; int j=1;
        a[{i,j}]=~a[{j,i}];''', ('BITS15:0', 'BITS15:3'), ['0', '1'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,1}]; int zero=0;
        if(false) {a[{1/zero,0}]="10";}''',
        ('BITS15:0', 'BITS15:1', 'BITS15:2', 'BITS15:3'), ['0', '1', '0', '1'])
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,1}]; int i=2;
        a[{i}]="1";''', (), [], diagnostic='assertion failed in ASSERT')
    check_program(bra, '''bit[4] bits="1010"; let a=bits[{3,1}]; uint i=uint(-1);
        a[{i}]="1";''', (), [], diagnostic='UINT to INT conversion out of range')
    print('Runtime bit alias index-set assignment numerical checks passed')


if __name__ == '__main__':
    main()
