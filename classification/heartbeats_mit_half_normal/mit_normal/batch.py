"""Historical batches of accuracy-selected normal split evaluations."""

import argparse
import subprocess
import sys

from .paths import SCRIPT_DIR


def _run(worker, readout, *options):
    script = SCRIPT_DIR / f"{worker}_testing_topconfigs_mit.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--readout",
            readout,
            "--maxsize",
            "50000",
            *options,
        ],
        check=True,
    )


def classical():
    argparse.ArgumentParser(description=__doc__).parse_args()
    for readout in ("linear", "rf", "svm_scaled"):
        for nodes in (100, 300, 500):
            _run("classical", readout, "--nodes", str(nodes))


def quantum_and_readout():
    argparse.ArgumentParser(description=__doc__).parse_args()
    for readout in ("linear", "rf", "svm_unscaled"):
        _run("final_layer", readout)
        for qubits in (2, 3, 4, 5):
            _run("quantum", readout, "--n_qubits", str(qubits))
