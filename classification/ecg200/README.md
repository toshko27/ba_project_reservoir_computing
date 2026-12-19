# ECG200 workflow

Run these commands from `classification/ecg200/` with the project Python
environment active. The implementations live in the local [`ecg200_pipeline/`](ecg200_pipeline/)
package. The scripts below use that package directly.

## Pipeline components

- `ecg200_pipeline/paths.py` locates the experiment, dataset, studies and plots.
- `ecg200_pipeline/data.py` extracts the UCR archive.
- `ecg200_pipeline/workflow.py` loads and preprocesses data, builds features and runs CV.
- `ecg200_pipeline/optimization/` contains Optuna workers, the runner and F1 exporter.
- `ecg200_pipeline/testing/` contains shared test logic, model workers and the runner.

## Data

The repository includes `data/ecg200/source/ECG200.zip`. Run the following
command from this experiment directory to create the training and test arrays
in `data/ecg200/processed/ECG200_extracted.npz` before starting the studies.

```bash
python extract_ecg200.py
```

The study databases and selected configurations are generated locally.
The default target is 75 completed trials per readout variant and size.
Run all three studies before exporting configurations and testing them.
The test metric is binary F1 for the original UCR label +1.

## Optimize, export and test

```bash
python run_optuna_studies_ecg200.py quantum
python run_optuna_studies_ecg200.py classical
python run_optuna_studies_ecg200.py readout

python studies/extract_top_configs_f1.py all

python run_testing_topconfigs_ecg200.py quantum
python run_testing_topconfigs_ecg200.py classical
python run_testing_topconfigs_ecg200.py readout
```

Use `--dry-run` with either runner to preview commands. Testing uses the ECG200
F1 top-config CSVs in `studies/` by default; `--top-config-csv` selects another
file. Standard test results are written under `studies/testing_results/`.

## Verify saved configurations

Run `python studies/extract_top_configs_f1.py --verify` to compare the saved
CSVs byte for byte with the completed trials in SQLite. The extractor reads
the databases in read-only mode. For each readout and reservoir size it picks
the highest mean validation F1, breaking ties by the lowest trial number.
Use `--overwrite` only when you intend to replace existing selections.

## Reservoir seed robustness

Run the F1-selected classical and quantum configurations with reservoir seeds
42 through 61 on the fixed ECG200 train/test split:

```bash
python run_testing_topconfigs_ecg200.py classical --seed-sweep --jobs 6
python run_testing_topconfigs_ecg200.py quantum --seed-sweep --jobs 6
```

Add `--dry-run` to preview the commands. Sweep metrics are written to
`studies/<top-config-name>_testing_results_weighted_seed_sweep.csv`. Reports are
kept in
`studies/weighted_reporting_plots_<top-config-name>_<readout>/seed_<number>/`.
Repeating a sweep skips completed seeds for the same selected configuration.
The readout-only model has no reservoir seed to sweep.

After both sweeps finish, run [the seed robustness notebook](plots/seed_robustness.ipynb)
from `plots/` to generate `seed_robustness_boxplots.png` and
`seed_robustness_significance.csv`.
