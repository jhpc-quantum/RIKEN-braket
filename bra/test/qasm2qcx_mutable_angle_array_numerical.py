#!/usr/bin/env python3
"""Execute mutable angle array iterator assignments through bra (#836)."""

import argparse
import pathlib
import resource
import subprocess

from qasm2qcx_runtime_for_numerical import check_program, qasm2qcx


def check_gate_program(bra: pathlib.Path, source: str, expected_outcome: str) -> None:
    # MPI builds can default to more page qubits than this one-qubit circuit.
    help_result = subprocess.run([str(bra), '--help'], text=True, capture_output=True, check=True, timeout=30)
    options = ['--page-qubits', '0'] if '--page-qubits' in help_result.stdout else []
    original = qasm2qcx.convert('OPENQASM 3.0; ' + source)
    for fused in (False, True):
        lines = original.copy()
        if fused:
            lines.insert(1, 'BEGIN FUSION')
            lines.insert(lines.index('M 0'), 'END FUSION')
        lines.extend(('PRINTLN RESULT63', 'PRINTLN A1:0', 'PRINTLN A1:1'))
        result = subprocess.run([str(bra), *options], input='\n'.join(lines) + '\n',
                                text=True, capture_output=True, check=True, timeout=30)
        if [line.strip() for line in result.stdout.splitlines()] != [expected_outcome, '0', '8']:
            raise RuntimeError(f'Angle gate check failed (fused={fused})\nsource:\n{source}'
                               f'\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")}; angle[4] total=0.0;
        for angle[4] value in a {total+=value; value=angle[4]("0011"); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['9', '1', '2'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")}; angle[8] total=0.0;
        for angle[8] value in a {value=angle[4]("0011"); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['96', '1', '2'])
    check_program(bra, '''array[angle[4],1] a={0.0}; angle[8] wide=angle[8]("10100101"); angle[4] total=0.0;
        for angle[4] value in a {value=wide; total+=value;}''', ('TOTAL31',), ['10'])
    native_width = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    check_program(bra, '''array[angle[4],1] a={angle[4]("0001")}; angle total=0.0;
        for angle value in a {value=angle[4]("0011"); total=value;}''',
        ('TOTAL31', 'A1:0'), [str(3 << (native_width - 4)), '1'])
    check_program(bra, '''array[angle[4],3] a={angle[4]("0001"),angle[4]("0010"),angle[4]("0011")};
        int first=1; angle[4] total=0.0;
        for angle[4] value in a[first:2] {total+=value; value=angle[4]("0101"); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1', 'A1:2'), ['15', '1', '2', '3'])
    check_program(bra, '''int[8] value=7; array[angle[4],1] a={0.0}; angle[4] total=0.0;
        for angle[4] value in a {value=pi/2; value=value; total+=value;}''',
        ('TOTAL31', 'VALUE31'), ['4', '7'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")}; angle[8] total=0.0;
        for angle[8] value in a {
            for angle[4] value in a {value=angle[4]("0011"); total+=value;}
            total+=value;
        }''', ('TOTAL31', 'A1:0', 'A1:1'), ['240', '1', '2'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")}; angle[4] total=0.0;
        for angle[4] value in a {total+=value; value=angle[4]("0011"); a[1]=angle[4]("0100"); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['11', '1', '4'])
    check_program(bra, '''array[angle[4],3] a={angle[4]("0001"),angle[4]("0010"),angle[4]("0011")}; angle[4] total=0.0;
        for angle[4] value in a {if(value==angle[4]("0010")) {value=angle[4]("0101"); continue;}
            value=angle[4]("0100"); total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1', 'A1:2'), ['8', '1', '2', '3'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")}; angle[4] total=0.0;
        for angle[4] value in a {while(value==angle[4]("0001")) {value=angle[4]("0011");} total+=value;}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['5', '1', '2'])
    check_program(bra, '''array[angle[4],2] a={angle[4]("0001"),angle[4]("0010")}; angle[4] total=0.0;
        for angle[4] value in a {total+=value; if(value==angle[4]("0010")) {value=0.0; break;}}''',
        ('TOTAL31', 'A1:0', 'A1:1'), ['3', '1', '2'])
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi};
        for angle[4] value in a {p(value) q; value=pi;} h q; bit result=measure q;''', '1')
    check_gate_program(bra, '''include "stdgates.inc"; qubit q; h q;
        array[angle[4],2] a={0.0,pi};
        for angle[4] value in a {value=pi; p(value) q;} h q; bit result=measure q;''', '0')
    print('Mutable angle array iterator numerical checks passed')


if __name__ == '__main__':
    main()
