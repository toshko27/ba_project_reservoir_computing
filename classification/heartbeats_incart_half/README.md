# INCART half split

Use the project Python environment from this experiment directory. The root
scripts call the [incart package](incart/). Paths are defined in
[incart/paths.py](incart/paths.py).

## Required inputs

The INCART recordings, processed split and historical configuration CSVs
are absent from a fresh clone. Restore `data/incart/half/processed/incart_beats_257.pkl`
at the repository root or rebuild it from the raw records as described below.
For evaluation, copy the original MIT accuracy selections into this experiment's
`studies/` directory using these filenames.

- `classical_reservoir_mit_top_configs.csv`
- `quantum_reservoir_mit_top_configs.csv`
- `final_layer_mit_top_configs.csv`

## Evaluate the saved 257 Hz split

The workers select classes 0, 1 and 2, applying the cap separately to each split.
Preview the historical grids with these commands.

    python classical_subprocess_orchestrator_incart.py --dry-run
    python subprocess_test_topconfigs_incart_quantum.py --dry-run

Remove `--dry-run` to run them. The classical grid skips the 500-node random
forest. The second grid runs readout and quantum evaluations together.
For a single model use `python -m incart.testing.runner quantum --dry-run`
or substitute `readout` or `classical`. The grids cap each class at 50,000.
Results append to `studies/*_weighted_257.csv` and reports go to
`weighted_fragmentation_257/`. Repeated runs can replace report files.

## Data and reproduction

Place the 75 INCART records (`.hea`, `.dat` and `.atr` files) directly in
`data/incart/half/source/wfdb/` at the repository root. Run these commands
from the experiment directory.

```bash
python preprocessing_incart_half.py
python generate_incart_heartbeats.py
```

These overwrite `source/incartdb_half_257_true.pkl` and
`processed/incart_beats_257.pkl` under `data/incart/half/`, respectively. The preprocessing module
uses the stored record order from the original split, with 37 train and 38
test records. Each beat includes 90 samples before the peak and 110 starting
at the peak. Category 4 is excluded.

## Historical analyses

The historical Optuna study and measurement generator use `source/incartdb_half.pkl`.
Run `python optuna_cv_study.py --help` for the study options. Its original
default study name is heartbeats_mit_half_singleobjective. The measurement
generator requires a fresh measurements/bestconfigs_linear_incart directory
and refuses to overwrite an existing one. Open the root notebooks here.

The historical zplots.ipynb notebook requires
`data/incart/half/legacy/readout_kfold_scores_summary_3000.csv`.
This file was missing from the original INCART half dataset.
