#!/usr/bin/env python3
"""Check sized signed scalar declarations, assignments, and integer casts.

Run: python3 bra/test/qasm2qcx_signed_scalar_numerical.py --bra bra/bin/bra
"""

import argparse
import importlib.util
import pathlib
import subprocess


path = pathlib.Path(__file__).parents[1] / 'qcx' / 'qasm2qcx.py'
spec = importlib.util.spec_from_file_location('qasm2qcx', path)
qasm2qcx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qasm2qcx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    bra = parser.parse_args().bra.resolve()
    width = qasm2qcx.QASM2QCXConverter.QCX_UINT_WIDTH
    maximum = qasm2qcx.QASM2QCXConverter.QCX_UINT_MAX
    minimum = qasm2qcx.QASM2QCXConverter.QCX_INT_MIN
    source = f'''OPENQASM 3.0;
        const int[8] C = 128;
        int[8] a = C;
        int[8] b = -129;
        int s = 255;
        int[8] c = s;
        c = c;
        uint u = {maximum};
        int[{width}] d = u;
        int[1] e = 1;
        int f = int[8](s);
        uint sign = {1 << (width - 1)};
        int[{width}] minimum = sign;
        int zero = 0;
        if (false) {{ a = 1 / zero; }}
        float realvalue = -129.9;
        complex complexvalue = 128.9 + 7.0im;
        int[8] fromreal = int[8](realvalue);
        int[8] fromcomplex = int[8](complexvalue);
        float outofrange = 1e100;
        if (false) {{ fromreal = int[8](outofrange); }}
    '''
    lines = qasm2qcx.convert(source)
    lines.extend(f'PRINTLN {name}' for name in ('A1', 'B1', 'C1', 'D1', 'E1', 'F1', 'MINIMUM127', 'S1', 'U1'))
    lines.extend(f'PRINTLN {name}' for name in ('FROMREAL255', 'FROMCOMPLEX2047'))
    result = subprocess.run([str(bra)], input='\n'.join(lines) + '\n', text=True,
                            capture_output=True, timeout=30)
    expected = ['-128', '127', '-1', '-1', '-1', '-1', str(minimum), '255', str(maximum), '127', '-128']
    if result.returncode or result.stdout.splitlines() != expected:
        raise RuntimeError(f'Signed scalar test failed: exit={result.returncode}\n'
                           f'stdout={result.stdout}\nstderr={result.stderr}\n'
                           f'QCX:\n{chr(10).join(lines)}')
    print('Sized signed scalar execution passed')


if __name__ == '__main__':
    main()
