"""Run the Bonn classical studies with the shared Optuna launcher."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    launcher = Path(__file__).resolve().with_name("run_optuna_studies_bonn.py")
    subprocess.run(
        [sys.executable, str(launcher), "classical", *sys.argv[1:]], check=True
    )
