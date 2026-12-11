#!/usr/bin/env python3
"""Check MPI page-qubit validation and valid state evolution.

Examples:
  python3 bra/test/page_qubit_validation_numerical.py --bra /path/to/mpi-bra
  python3 bra/test/page_qubit_validation_numerical.py --bra /path/to/mpi-bra --mpiexec mpiexec --ranks 2
"""

import argparse
import pathlib
import re
import resource
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=pathlib.Path)
    parser.add_argument('--mpiexec', default='mpiexec')
    parser.add_argument('--ranks', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    with tempfile.TemporaryDirectory(prefix='bra-page-qubits-') as directory:
        path = pathlib.Path(directory) / 'circuit.qcx'

        def run(mode, local_qubits, pages, operation='', default_pages=False):
            # Two simple ranks add one global qubit; two unit ranks use one unit qubit.
            total_qubits = local_qubits + (args.ranks == 2)
            path.write_text(f'QUBITS {total_qubits}\n{operation}DO AMPLITUDES\n')
            command = [str(args.bra.resolve()), '--mode', mode, '--file', str(path)]
            if not default_pages:
                command += ['--page-qubits', str(pages)]
            if mode == 'unit':
                command += ['--unit-qubits', str(args.ranks == 2 and 1 or 0),
                            '--unit-processes', str(args.ranks)]
            if args.ranks > 1:
                command = [args.mpiexec, '-n', str(args.ranks), *command]
            return subprocess.run(command, text=True, capture_output=True, timeout=30)

        def check_error(result, expected):
            if result.returncode == 0 or expected not in result.stderr or 'Operations finished:' in result.stdout:
                raise RuntimeError(f'Expected rejection {expected!r}: {result}')

        def check_amplitudes(result, total_qubits):
            amplitudes = {int(bits, 2): complex(float(real), float(imag)) for bits, real, imag in
                          re.findall(r'^([01]+) => (\S+) \+ (\S+) i$', result.stdout, re.MULTILINE)}
            expected = {index: (2 ** -0.5 if index < 2 else 0) for index in range(1 << total_qubits)}
            if (result.returncode != 0 or amplitudes.keys() != expected.keys()
                    or any(abs(amplitudes[index] - value) > 2e-6 for index, value in expected.items())):
                raise RuntimeError(f'Unexpected amplitudes: {result}')

        for mode in ('simple', 'unit'):
            for local, pages in ((0, 2), (1, 2), (2, 2), (1, 4294967295)):
                for operation in ('', 'H 0\n') if local else ('',):
                    result = run(mode, local, pages, operation)
                    check_error(result, f'page qubits {pages} must be less than the number of local qubits {local}')
            check_error(run(mode, 1, 2, 'H 0\n', default_pages=True),
                        'page qubits 2 must be less than the number of local qubits 1')
            result = run(mode, 0, 0)
            if result.returncode != 0 or '1 + 0 i' not in result.stdout:
                raise RuntimeError(f'Zero-local-qubit non-paged state failed: {result}')
            for local, pages in ((1, 0), (3, 2)):
                check_amplitudes(run(mode, local, pages, 'H 0\n'), local + (args.ranks == 2))
            check_error(run(mode, 3, 2, 'CX 0 1\n'),
                        'operated qubits 2 must not exceed the number of non-page qubits 1')

    print(f'MPI page-qubit validation checks passed ({args.ranks} rank(s))')


if __name__ == '__main__':
    main()
