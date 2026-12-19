# Bonn seizure detection

Run these commands from this folder (`classification/seizuredetect_bonn/`) with your project Python environment active.

## Package and data

Supply the Bonn EEG signals separately. The studies generate results locally. To start from
raw data, place all five sets of signals directly in `data/bonn/source/` at
the repository root. Use uppercase filename prefixes and lowercase `.txt`
extensions. The loader reads only files directly inside this directory.

```bash
python preprocessing_bonn.py
```

This creates `data/bonn/processed/seizure_data.pkl`.
[bonn/data.py](bonn/data.py) reads the `.txt` files in filename order and assigns
labels by prefix (`Z` and `O` → 0, `N` and `F` → 1, `S` → 2).

The scripts below call the runners in [bonn/optimization/](bonn/optimization/)
and [bonn/testing/](bonn/testing/). You can also preview jobs directly from
`classification/seizuredetect_bonn/` using the package modules.

```bash
python -m bonn.optimization.runner classical --dry-run
```

## Optuna studies and configuration export

Run all three studies before exporting the selected configurations to
`studies/`. Existing exports require `--overwrite`.

```bash
python run_optuna_studies_bonn.py quantum
python run_optuna_studies_bonn.py classical
python run_optuna_studies_bonn.py readout
python studies/extract_top_configs_f1.py
```

## Test top configurations

```bash
python run_testing_topconfigs_bonn.py quantum
python run_testing_topconfigs_bonn.py classical
python run_testing_topconfigs_bonn.py readout
```

Testing uses the existing F1 top-config CSVs by default. Add `--dry-run` to preview commands, or `--help` to see options.

## Verify saved configurations

Run `python studies/extract_top_configs_f1.py --verify` to compare the saved
CSVs byte for byte with the completed trials in SQLite. The extractor reads
the databases in read-only mode. For each readout and reservoir size it picks
the highest mean validation F1, breaking ties by the lowest trial number.
Use `--overwrite` only when you intend to replace existing selections.

## Reservoir seed robustness

Run the F1-selected classical and quantum configurations with reservoir seeds
42 through 61 while keeping the train/test split, classical PCA, and random
forest seed fixed at 42:

```bash
python run_testing_topconfigs_bonn.py classical --seed-sweep --jobs 6
python run_testing_topconfigs_bonn.py quantum --seed-sweep --jobs 6
```

Use `--dry-run` first to preview the 180 classical or 240 quantum commands.
Sweep runs write to separate `*_seed_sweep.csv` files and `seed_<number>` report
directories under `studies/`. The readout-only model has no reservoir seed to
vary. Repeating a sweep skips seeds already recorded for the same selected
configuration, so interrupted sweeps can be resumed. A single-run `--seed`
command continues to use the original result paths.

After both sweeps finish, run [the seed robustness notebook](plots/seed_robustness.ipynb)
from `plots/` to generate `seed_robustness_boxplots.png` and
`seed_robustness_significance.csv`.
