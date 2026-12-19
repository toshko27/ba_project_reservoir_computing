# MIT-BIH half heartbeat classification

Activate the project Python environment and run these commands from this directory.

## Reproduce the experiment

The checkout omits the split pickles, Optuna databases and configuration CSVs.
Restore the [MIT half data](../../data/mitdb/half/README.md) first. Create the
output directories with `mkdir -p studies plots`. For a new run, complete the
Optuna studies below, then extract the F1 configurations before testing.
To run only the seed sweep, supply the two reservoir
`studies/*_reservoir_mit_top_configs_f1.csv` files and the processed split.
Even a sweep dry run reads both configurations and checks the split metadata.

## Package and commands

The root Python scripts preserve the existing command lines, including direct
worker calls. The local [mit package](mit/) uses shared models and experiment
helpers from [bioqrc](../../bioqrc/).

| Task | Implementation |
|---|---|
| Locate datasets and outputs | [paths](mit/paths.py) |
| Generate and preprocess beats | [generate](mit/generate.py), [data](mit/data.py) |
| Schedule and run studies | [optimization runner](mit/optimization/runner.py) and the model workers in [optimization](mit/optimization/) |
| Read trials and select configurations | [SQLite reader](../../bioqrc/trials.py), [F1 ranking](../../bioqrc/extraction.py), [MIT exports](mit/optimization/extract.py) |
| Evaluate configurations and seed sweeps | [testing runner](mit/testing/runner.py) and the model workers in [testing](mit/testing/) |

For Python imports from this directory, use package names such as
`from mit.paths import STUDY_DIR`. The root `testing_topconfigs_common_mit.py`
keeps the normal-split notebook's imports working. To invoke a module directly,
use `python -m mit.optimization.extract all --verify` or the equivalent
root script shown below.

## Shared preprocessing

The six workers and the metrics collection script use [mit/data.py](mit/data.py).
The saved split retains category 3. Classification selects labels 0, 1 and 2,
keeps the first beats per class in input order and preserves record IDs for
grouped cross-validation. Each split has its own cap. The studies and testing
runner default to 50,000 per class, direct testing workers to 3,000 and metrics
collection to 5,000.

Classical reservoirs scale each beat to the range from −0.8 to 0.8. Quantum
reservoirs normalize each beat to the range from 0.05 to 0.95 before converting
it to a JAX array. Readout-only workers use the flattened beats directly.

Run `python -m pytest -o addopts="" tests` from this directory for the MIT
regression checks. They use temporary files and need no saved dataset.

## Optuna studies

```bash
python run_optuna_studies_mit.py classical
python run_optuna_studies_mit.py quantum
python run_optuna_studies_mit.py readout
```

The runner reads the existing databases in `studies/` and schedules enough
additional trials to reach the target of 75 completed trials per readout and
reservoir size. Use `--target-complete-trials` to set a different target or
`--dry-run` to preview the commands.

The three workers share [Optuna setup and reporting](mit/optimization/common.py).
Each worker defines its own search space and feature generation. Trials maximize
mean validation F1 over ten record-grouped folds. The default sampler is TPE
with seed 42. A direct worker invocation defaults to 50 additional trials.

Classical databases are separate for each readout and node count. Quantum
databases group all sizes for a readout and record `n_qubits` on each trial.
Readout-only studies use one database per readout.

Direct worker invocations require `--resume-existing-db` to append to an
existing database. The runner supplies this flag automatically.
`--overwrite-existing-db` deletes the selected database and its SQLite
sidecars. Use a plain file URL for overwrites. Relative URLs such as
`sqlite:///trial.sqlite3` resolve from the worker's working directory.

## Extract and verify F1 configurations

Run [the F1 extractor](mit/optimization/extract.py) from this directory.
It reads the named SQLite studies in read-only mode. The older
`studies/*_all_trials.csv` files belong to historical workflows.

```bash
python extract_top_configs_mit.py all --include-trials
python extract_top_configs_mit.py all --verify
python extract_top_configs_mit.py quantum --output-dir studies/review
```

Use `classical`, `quantum`, `readout` or `all`. Selection considers completed
trials only. For each readout variant and size, the highest mean validation
F1 wins. Ties go to the lowest trial number. Every expected group must have a
completed trial. The extractor does not require the runner's 75-trial target.

- `*_top_configs_f1.csv` contains the exact columns used for testing. Parameter
  formatting and fold averages matter because the sweep hashes the CSV strings.
- `*_top_configs_f1_sources.csv` records each winner's database, study and trial.
  The quantum source column preserves flags for qubit counts inferred from
  historical trial batches. The extractor reads the stored qubit count directly.
- `--include-trials` adds `*_top_configs_f1_trials.csv` with parameters and
  validation metrics for every completed trial.

The default output directory is the study root (`--study-dir`, normally
`studies/`). Existing files are never overwritten. After adding trials, use
a fresh `--output-dir` to compare new winners with the saved baseline.
`--verify` writes nothing and compares the selected CSVs byte for byte,
including any existing source CSVs. Add `--include-trials` to check the full
exports too. The generated CSVs are Git-ignored and can be rebuilt from the
databases.

## Test top configurations

```bash
python run_testing_topconfigs_mit.py classical
python run_testing_topconfigs_mit.py quantum
python run_testing_topconfigs_mit.py readout
```

Testing uses the existing F1 top-configuration CSVs in `studies/`. Add
`--dry-run` to preview commands or `--jobs` to set the number of concurrent
evaluations.

The workers share [evaluation](mit/testing/evaluation.py) and
[reporting](../../bioqrc/reporting.py). Classical
and quantum workers supply their own reservoir features. The readout-only
worker uses the beats directly. [Configuration and result helpers](mit/testing/common.py)
also serve the runner and the seed robustness notebooks.

The runner selects by mean validation F1. Direct worker calls without
`--f1` or `--reservoir-seed` retain the historical validation-accuracy
selection and append to the older weighted CSVs. In those files the
readout-only model retains its original `test_quantum` label. The F1
readout-only results use `test_readout`. Repeating an F1 evaluation replaces
the row for the same family, size, class cap and seed.

## Reservoir seed robustness

```bash
python run_testing_topconfigs_mit.py classical --seed-sweep --jobs 1
python run_testing_topconfigs_mit.py quantum --seed-sweep --jobs 1
```

The runner uses the existing F1 top-configuration CSVs in `studies/`. For each
reservoir size, it selects one configuration per readout family by mean validation
F1, then evaluates it with reservoir seeds 42 through 61. The full sweep has 180
classical and 240 quantum evaluations. It uses the saved split in
`../../data/mitdb/half/processed/mitdb_beats.pkl`, caps each class at 50,000 examples per split, and fixes
the classical PCA and random forest seeds at 42.

Results are saved to `studies/*_testing_results_weighted_seed_sweep.csv`, with
classification reports and confusion matrices under
`studies/seed_sweep_reports/`. To resume, rerun the same command. The runner
checks the selected configuration, dataset, class cap, seeds, and report files
before skipping a completed evaluation.

Use `python run_seed_sweep_mit.py --jobs 1` to run both
reservoir sweeps. For a smaller verification run, specify the sizes, readouts,
seeds, and per-class cap.

```bash
python run_testing_topconfigs_mit.py classical --seed-sweep --sizes 100 --readouts rf --seeds 42 43 --maxsize 256
python run_testing_topconfigs_mit.py quantum --seed-sweep --sizes 2 --readouts svm --seeds 42 43 --maxsize 256
```

Run the [seed robustness notebook](analysis/robustness/seed_robustness.ipynb)
during the sweep to see progress and summarize
the results collected so far. Once all 420 evaluations finish, the notebook
generates the final macro-F1 summary, boxplots, and paired permutation tests
with Holm-adjusted p-values.

## Analysis

Open the notebooks from the repository root, this experiment directory or
the notebook's own directory. Run the first code cell to locate the MIT
data, studies and plot directories.

| Purpose | Location | Inputs and outputs |
|---|---|---|
| Baselines | [Baseline notebook](analysis/baselines/baselines_mit.ipynb) | Reads cached four-qubit measurements |
| F1 rankings | [Classical](analysis/optimization/plot_classical_reservoir_f1.ipynb), [quantum](analysis/optimization/plot_multiobjective_f1.ipynb), [readout](analysis/optimization/plot_final_layer_f1.ipynb) | Reads completed trials directly from SQLite and displays ranked validation tables |
| Seed robustness | [Sweep analysis](analysis/robustness/seed_robustness.ipynb) | Writes summary, significance tests and boxplots to `plots/` |
| Testing | [Exploratory notebooks and comparison script](analysis/testing/) | The comparison script reads historical unweighted results and saves figures in `studies/comparison_plots_testing_mit/` |
| Capacity | [Capacity scripts](analysis/capacity/) | Reads historical trial CSVs. Rerunning the simulations can replace figures and metrics in `studies/` and uses unseeded random data |

The [ranking helper](analysis/optimization/rankings.py) reads the stored
`n_qubits` attribute. This corrects the old batch-based labels for quantum
`svm_unscaled` trials 225 and 300, which used four and five qubits respectively.

## Folder layout

- `mit/paths.py` defines input and output locations relative to this experiment.
- [MIT half data](../../data/mitdb/half/) holds the saved splits and cached measurements.
- `studies/` holds Optuna databases, top configurations, test results and historical plots.
- `plots/` holds generated seed robustness outputs and thesis figures.
- `experiments/` holds fragmentation reports, full-dataset runs, older measurement experiments and their previous launchers. Measurement notebooks stay alongside their local inputs.
- [Archived study workflows](experiments/legacy/studies/) include the old single- and multi-objective notebooks and CSV extractors. Historical exports go to `experiments/legacy/studies/exports/`. Archived extractors first look there for trial CSVs, then fall back to `studies/`. Use the root-level F1 extractor for current runs.

## Data and dry runs

The data root is `data/mitdb/half/` relative to the repository root. The
`source/mitdb.pkl` file already contains the train/test split. Workers use
`processed/mitdb_beats.pkl` (51,001 training and 49,690 test beats).
The generator uses 90 samples before each peak and 110 from the peak onward,
and excludes category 4. Fragmented inputs, cached features and historical
analysis are in `fragmentation/`, `measurements/` and `legacy/`, respectively.
The [normal split](../heartbeats_mit_half_normal/README.md) shares these workers and uses
`data/mitdb/half_normal/processed/mitdb_beats_normal.pkl` at the repository root.

Keep a separate backup of the data root and `studies/`, including reports.
Git ignores the pickles, SQLite databases, and CSVs. Preserve
modification times at nanosecond precision when restoring the processed split.
The sweep uses its filename, size and timestamp to identify completed runs.
Running `python generate_mitdb_heartbeats.py` overwrites that split and changes
its timestamp. Existing sweeps do not require regeneration.

Preview pending trials and seed evaluations from this experiment directory.

```bash
python run_optuna_studies_mit.py classical --dry-run
python run_optuna_studies_mit.py quantum --dry-run
python run_optuna_studies_mit.py readout --dry-run
python run_seed_sweep_mit.py --dry-run
```
