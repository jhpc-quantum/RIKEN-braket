#!/usr/bin/env python3
"""Execute the sized signed conversion foundation independently of lowering.

Run: python3 bra/test/qasm2qcx_signed_conversion_foundation_numerical.py --bra bra/bin/bra
"""

import argparse
import ctypes
import importlib.util
import pathlib
import subprocess


path = pathlib.Path(__file__).parents[1] / 'qcx' / 'qasm2qcx.py'
spec = importlib.util.spec_from_file_location('qasm2qcx', path)
qasm2qcx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qasm2qcx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', type=pathlib.Path, required=True)
    bra = parser.parse_args().bra.resolve()
    program = qasm2qcx.openqasm3.parse('OPENQASM 3.0; int s; uint u; float f; complex z;')
    converter = qasm2qcx.QASM2QCXConverter(program)
    converter.visit(program)
    lines = converter._QASM2QCXConverter__qcx_lines
    emit = converter._QASM2QCXConverter__emit_signed_scalar_conversion
    release = converter._QASM2QCXConverter__release_temporary_variable
    width = ctypes.sizeof(ctypes.c_int) * 8
    expected = []
    for bits in (*range(1, 7), 8, width):
        sign, modulus = 1 << (bits - 1), 1 << bits
        patterns = (range(modulus) if bits <= 6 else
                    sorted({0, 1, sign - 1, sign, sign + 1, modulus - 1}))
        for pattern in patterns:
            expected_value = pattern if pattern < sign else pattern - modulus
            inputs = [(qasm2qcx.ValueType.UINT, pattern),
                      (qasm2qcx.ValueType.INT, expected_value)]
            if pattern != expected_value and pattern < (1 << (width - 1)):
                inputs.append((qasm2qcx.ValueType.INT, pattern))
            for operand_type, value in inputs:
                variable = 'U1' if operand_type == qasm2qcx.ValueType.UINT else 'S1'
                lines.append(f'LET {variable} := {value}')
                result = emit(variable, operand_type, qasm2qcx._SignedIntegerType(bits, True))
                lines.append(f'PRINTLN {result} {variable}')
                release(result)
                expected.append(f'{expected_value} {value}')
    for bits in (1, 8, width):
        for value in (-129.9, -1.9, -0.9, 0.9, 1.9, 128.9, 255.9):
            truncated = int(value)
            pattern = truncated % (1 << bits)
            converted = pattern if pattern < (1 << (bits - 1)) else pattern - (1 << bits)
            for operand_type, variable in ((qasm2qcx.ValueType.FLOAT, 'F1'),
                                           (qasm2qcx.ValueType.COMPLEX, 'Z1')):
                if operand_type == qasm2qcx.ValueType.FLOAT:
                    lines.append(f'LET F1 := {value}')
                else:
                    lines.append(f'APPLY Z1 <- COMPLEX :REAL:{value} :REAL:7.0')
                result = emit(variable, operand_type, qasm2qcx._SignedIntegerType(bits, True))
                lines.append(f'PRINTLN {result}')
                release(result)
                expected.append(str(converted))
    result = subprocess.run([str(bra)], input='\n'.join(lines) + '\n', text=True,
                            capture_output=True, timeout=60)
    actual = result.stdout.splitlines()
    if result.returncode or actual != expected:
        index = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                     min(len(actual), len(expected)))
        raise RuntimeError(f'Conversion foundation failed at case {index}: '
                           f'actual={actual[index:index + 1]}, expected={expected[index:index + 1]}, '
                           f'exit={result.returncode}, stderr={result.stderr}')
    print(f'Checked {len(expected)} signed conversion cases')


if __name__ == '__main__':
    main()
