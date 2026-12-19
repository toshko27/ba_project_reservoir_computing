"""Schedule the historical INCART evaluation grids."""

import argparse
import shlex
import subprocess
import sys
from ..paths import EXPERIMENT_DIR


def jobs(model):
    if model == "classical":
        for readout in ("linear", "rf", "svm_scaled"):
            for nodes in (100, 300, 500):
                if nodes == 500 and readout == "rf":
                    continue
                yield "classical", readout, ["--nodes", str(nodes)]
    else:
        for readout in ("rf", "svm_unscaled"):
            if model in ("readout", "combined"):
                yield "final_layer", readout, []
            if model in ("quantum", "combined"):
                for qubits in (2, 3, 4, 5):
                    yield "quantum", readout, ["--n_qubits", str(qubits)]


def main(model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if model is None:
        parser.add_argument(
            "model", choices=("classical", "quantum", "readout", "combined")
        )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for worker, readout, options in jobs(model or args.model):
        script = EXPERIMENT_DIR / f"{worker}_testing_topconfigs_incart.py"
        command = [sys.executable, str(script), "--readout", readout]
        size = ["--maxsize", "50000"]
        command.extend(options + size if worker == "classical" else size + options)
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=EXPERIMENT_DIR, check=True)


if __name__ == "__main__":
    main()
