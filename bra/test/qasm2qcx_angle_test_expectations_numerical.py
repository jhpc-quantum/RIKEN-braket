#!/usr/bin/env python3
"""Verify the supported angle operations removed from old rejection tests."""

import argparse
import pathlib
import resource

from qasm2qcx_runtime_for_numerical import check_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', type=pathlib.Path, required=True)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    prefix = '''array[angle[4],2] phases={angle[4]("1010"),angle[4]("0011")};
        angle[4] result=angle[4]("1100"); int zero=0; '''
    body = '''for angle[4] value in phases {
        value &= result; value <<= (1/zero); result=value;
    }'''
    for wrapper in ('for int outer in [1:0] {{ {} }}', 'if(false) {{ {} }}',
                    'while(false) {{ {} }}'):
        check_program(bra, prefix + wrapper.format(body),
                      ('RESULT63', 'PHASES63:0', 'PHASES63:1'), ['12', '10', '3'])

    for operator, expected in (('=', '0'), ('^=', '10')):
        check_program(bra, '''angle[4] a=angle[4]("1010"); int start=0; int stop=3;
            a[start:stop] ''' + operator + ' "0000";', ('A1',), [expected])

    check_program(bra, '''angle[4] a=angle[4]("0000"); bit[8] flags="10110011";
        int start=1; int stop=4; a[0:3]=~flags[start:stop];''', ('A1',), ['6'])
    print('Updated angle test expectations numerical checks passed')


if __name__ == '__main__':
    main()
