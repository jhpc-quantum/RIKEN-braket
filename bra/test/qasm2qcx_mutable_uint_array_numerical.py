#!/usr/bin/env python3
"""Execute mutable UINT array iterator assignments through bra (#828)."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''array[uint[4],3] a={1,2,3}; uint total=0;
        for uint[4] v in a {total+=v; v=uint[8](255); total+=v;}''',
        ('TOTAL31', 'A1:0', 'A1:1', 'A1:2'), ['51', '1', '2', '3'])
    check_program(bra, '''array[uint[4],2] a={1,2}; uint total=0;
        for uint[8] v in a {total+=v; v=uint[8](255); a[1]=uint[4](5); total+=v;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['516', '1', '5'])
    check_program(bra, '''array[uint[4],3] a={1,2,3}; int first=1; uint total=0;
        for uint[4] v in a[first:2] {total+=v; v=uint[4](7); total+=v;}''',
        ('TOTAL31',), ['19'])
    check_program(bra, '''array[uint[4],2] a={1,15}; uint total=0;
        for uint[4] v in a {v=v+uint[4](1); total+=v;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['2', '1', '15'])
    check_program(bra, '''array[uint[4],1] a={15}; uint total=0;
        for uint[4] v in a {v+=uint[4](1); total+=v;}
        for uint[4] v in a {v-=uint[4](1); total+=v;}
        for uint[4] v in a {v*=uint[4](2); total+=v;}
        for uint[4] v in a {v/=uint[4](2); total+=v;}
        for uint[4] v in a {v%=uint[4](2); total+=v;}
        for uint[4] v in a {v**=uint[4](2); total+=v;}
        for uint[4] v in a {v&=uint[4](6); total+=v;}
        for uint[4] v in a {v|=uint[4](0); total+=v;}
        for uint[4] v in a {v^=uint[4](3); total+=v;}
        for uint[4] v in a {v<<=uint[4](1); total+=v;}
        for uint[4] v in a {v>>=uint[4](1); total+=v;}''',
        ('TOTAL31', 'A1:0'), ['91', '15'])
    check_program(bra, '''array[uint[4],2] a={1,1}; uint total=0;
        for uint[4] v in a {v+=v; if (v>uint[4](1)) {v<<=v;} total+=v;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['16', '1', '1'])
    check_program(bra, '''array[uint[4],2] a={1,2}; uint total=0;
        for uint[4] v in a {
            for uint[4] v in a {v=uint[4](5); total+=v;}
            total+=v;
        }''', ('TOTAL31', 'A1:0', 'A1:1'), ['23', '1', '2'])
    print('Mutable UINT array iterator numerical checks passed')


if __name__ == '__main__':
    main()
