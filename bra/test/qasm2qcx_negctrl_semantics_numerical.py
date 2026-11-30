#!/usr/bin/env python3
"""Characterize grouped and repeated negative controls on basis states.

Example:
  OMP_NUM_THREADS=1 python3 bra/test/qasm2qcx_negctrl_semantics_numerical.py --bra bra/bin/bra

Add --qiskit when Qiskit and its OpenQASM 3 importer are installed. Results
are observations, not an assertion that an interpretation is normative.
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import re
import resource
import subprocess
import sys


CONVERTER_PATH = Path(__file__).resolve().parents[1] / 'qcx' / 'qasm2qcx.py'
SPEC = importlib.util.spec_from_file_location('qasm2qcx_negctrl_investigation', CONVERTER_PATH)
qasm2qcx = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qasm2qcx)


def source_for(modifier, first, second):
    preparation = ('x q[0]; ' if first else '') + ('x q[1]; ' if second else '')
    return ('OPENQASM 3.0; include "stdgates.inc"; qubit[5] q; '
            + preparation + f'{modifier} @ x q[0],q[1],q[2];')


def check_basis_state(probabilities, first, second):
    nonzero = [(index, probability) for index, probability in enumerate(probabilities) if probability > 1e-8]
    if len(nonzero) != 1 or abs(nonzero[0][1] - 1) > 1e-6:
        raise RuntimeError(f'Expected one deterministic basis state, got {nonzero}')
    index = nonzero[0][0]
    if index & ~7 or index & 3 != first + 2 * second:
        raise RuntimeError(f'Control or ancillary bits changed: {index}')
    return (index >> 2) & 1


def run_bra(bra, source):
    lines = qasm2qcx.convert(source)
    result = subprocess.run([str(bra)], input='\n'.join(lines + ['DO AMPLITUDES', '']),
                            text=True, capture_output=True, check=True, timeout=30)
    amplitudes = {int(index, 2): complex(float(real), float(imag)) for index, real, imag in
                  re.findall(r'^([01]+) => (\S+) \+ (\S+) i$', result.stdout, re.MULTILINE)}
    if set(amplitudes) != set(range(32)):
        raise RuntimeError(f'Incomplete bra amplitudes:\n{result.stdout}\n{result.stderr}')
    return [abs(amplitudes[index]) ** 2 for index in range(32)], lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bra', required=True, type=Path)
    parser.add_argument('--qiskit', action='store_true', help='also run the Qiskit OpenQASM 3 importer')
    options = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    bra = options.bra.resolve()
    report = {
        'bra_sha256': hashlib.sha256(bra.read_bytes()).hexdigest(),
        'converter_sha256': hashlib.sha256(CONVERTER_PATH.read_bytes()).hexdigest(),
        'python_version': sys.version.split()[0],
        'openqasm3_version': importlib.metadata.version('openqasm3'),
        'cases': {},
    }
    if options.qiskit:
        from qiskit import qasm3
        from qiskit.quantum_info import Statevector
        report['qiskit_version'] = importlib.metadata.version('qiskit')
        report['qiskit_qasm3_import_version'] = importlib.metadata.version('qiskit-qasm3-import')
        report['typing_extensions_version'] = importlib.metadata.version('typing-extensions')
    for modifier in ('negctrl(2)', 'negctrl @ negctrl'):
        cases = {}
        for first in (0, 1):
            for second in (0, 1):
                source = source_for(modifier, first, second)
                probabilities, lines = run_bra(bra, source)
                case = {'bra_target': check_basis_state(probabilities, first, second),
                        'qcx_gate': lines[-1]}
                if options.qiskit:
                    circuit = qasm3.loads(source)
                    case['qiskit_target'] = check_basis_state(
                        Statevector.from_instruction(circuit).probabilities(), first, second)
                cases[f'{first}{second}'] = case
        report['cases'][modifier] = cases
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
