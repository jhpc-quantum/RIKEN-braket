#!/usr/bin/env python3
"""Exercise converted signed arithmetic at native INT boundaries.

Run: python3 bra/test/qasm2qcx_signed_arithmetic_numerical.py --bra bra/bin/bra
"""

import argparse
import importlib.util
import pathlib
import resource
import subprocess


path = pathlib.Path(__file__).parents[1] / 'qcx' / 'qasm2qcx.py'
spec = importlib.util.spec_from_file_location('qasm2qcx', path)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', type=pathlib.Path, required=True)
    bra = parser.parse_args().bra.resolve()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    minimum = converter.QASM2QCXConverter.QCX_INT_MIN
    maximum = converter.QASM2QCXConverter.QCX_INT_MAX

    def execute(source, outputs=(), expected=None, overflow=False):
        lines = converter.convert('OPENQASM 3.0; ' + source)
        lines.extend(f'PRINTLN {name}' for name in outputs)
        result = subprocess.run([str(bra)], input='\n'.join(lines) + '\n',
                                text=True, capture_output=True, timeout=30)
        if overflow:
            valid = result.returncode != 0 and 'integer arithmetic overflow in LET ' in result.stderr
        else:
            valid = result.returncode == 0 and result.stdout.splitlines() == expected
        if not valid:
            raise RuntimeError(f'Converted signed arithmetic failed:\n{source}\n'
                               f'QCX:\n{chr(10).join(lines)}\n'
                               f'stdout: {result.stdout}\nstderr: {result.stderr}')

    for operator, lhs, rhs, answer in (('+', maximum, -1, maximum - 1),
                                       ('-', minimum, -1, minimum + 1),
                                       ('*', minimum, 1, minimum)):
        execute(f'int a={lhs}; int b={rhs}; int result=a {operator} b;',
                ('RESULT63', 'A1', 'B1'), [str(answer), str(lhs), str(rhs)])
        execute(f'int a={lhs}; int b={rhs}; a {operator}= b;',
                ('A1', 'B1'), [str(answer), str(rhs)])
        execute(f'array[int,2] v={{17,{lhs}}}; int i=1; int b={rhs}; v[i] {operator}= b;',
                ('V1:0', 'V1:1', 'I1'), ['17', str(answer), '1'])

    for operator, lhs, rhs in (('+', maximum, 1), ('-', minimum, 1),
                               ('*', minimum, -1)):
        for statement in (f'int result=a {operator} b;', f'a {operator}= b;',
                          f'v[i] {operator}= b;'):
            execute(f'int a={lhs}; int b={rhs}; array[int,2] v={{17,{lhs}}}; '
                    f'int i=1; {statement}', overflow=True)
        execute(f'int a={lhs}; int b={rhs}; bool run=false; '
                f'if (run) {{ a {operator}= b; }}', ('A1',), [str(lhs)])

    execute('uint[8] u=255; u+=uint[8](1); float f=1.5; f*=2.0;',
            ('U1', 'F1'), ['0', '3'])
    print('Converted signed arithmetic boundary, overflow, and skipped-path checks passed')


if __name__ == '__main__':
    main()
