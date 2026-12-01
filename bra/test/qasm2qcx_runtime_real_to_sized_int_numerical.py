#!/usr/bin/env python3
"""Execute checked runtime REAL and COMPLEX casts to sized INT with bra."""

import argparse
import ctypes
import importlib.util
import math
import pathlib
import resource
import subprocess


path = pathlib.Path(__file__).parents[1] / 'qcx' / 'qasm2qcx.py'
spec = importlib.util.spec_from_file_location('qasm2qcx', path)
qasm2qcx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qasm2qcx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra.resolve()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    def run(source, suffix=''):
        lines = qasm2qcx.convert('OPENQASM 3.0; ' + source)
        return subprocess.run([str(bra)], input='\n'.join(lines) + '\n' + suffix,
                              text=True, capture_output=True, timeout=30)

    width = ctypes.sizeof(ctypes.c_int) * 8
    limit = 1 << (width - 1)
    for value in (-float(limit), math.nextafter(-float(limit), math.inf),
                  math.nextafter(float(limit), -math.inf), -129.9, -0.9, 0.9, 128.9):
        for bits in (1, 8, width):
            pattern = math.trunc(value) % (1 << bits)
            expected = pattern - (1 << bits) if pattern >= 1 << (bits - 1) else pattern
            source = (f'float f = {value!r}; complex z = complex(f) + 7.0im; '
                      f'int[{bits}] a = int[{bits}](f); int[{bits}] b = int[{bits}](z);')
            result = run(source, 'PRINTLN A1\nPRINTLN B1\n')
            if result.returncode or result.stdout.splitlines() != [str(expected)] * 2:
                raise RuntimeError(f'Unexpected result for {value}, int[{bits}]: {result}')

    source = '''array[float, 2] values = {-129.9, 128.9}; int i = 1;
        array[complex, 2] numbers = {complex(values[0]), complex(values[1])};
        int[8] a = int[8](values[i]); int[8] b = int[8](numbers[i - 1]);
        a = int[8](float(a));
        float f = 1e100;
        if (false) { a = int[8](f); }
        bool c = false && int[8](f) == 0;'''
    result = run(source, 'PRINTLN A1\nPRINTLN B1\nPRINTLN I1\nPRINTLN C1\n')
    if result.returncode or result.stdout.splitlines() != ['-128', '127', '1', '0']:
        raise RuntimeError(f'Array or skipped-path conversion failed: {result}')

    for setup in ('float f = 1e100;', 'float f = -1e100;',
                  'float f = 1.0; float zero = 0.0; f /= zero;',
                  'float f = 0.0; float zero = 0.0; f /= zero;'):
        for operand in ('f', 'complex(f)'):
            result = run(setup + f' int[8] a = 3; a = int[8]({operand});')
            if result.returncode == 0 or 'REAL to INT conversion out of range' not in result.stderr:
                raise RuntimeError(f'Expected checked failure for {setup} {operand}: {result}')
    print('Runtime REAL/COMPLEX to sized INT checks passed')


if __name__ == '__main__':
    main()
