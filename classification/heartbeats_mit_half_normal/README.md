# MIT-BIH normal split seed sweep

Activate the project environment and work from this directory. Before the
dry run, create `studies/` with `mkdir -p studies` and supply both inputs
omitted from the checkout.

- Restore the processed normal split shown below, or generate it from the
  original normal split using `python generate_mitdb_heartbeats.py`.
- Restore the classical and quantum F1 configuration CSVs in the sibling
  [MIT half experiment](../heartbeats_mit_half/README.md), or run its
  reservoir studies and extract both configurations there.

```bash
python run_seed_sweep_mit.py --dry-run
python run_seed_sweep_mit.py --jobs 1
```

For one model at a time, use either command below.

```bash
python run_testing_topconfigs_mit.py classical --seed-sweep --jobs 1
python run_testing_topconfigs_mit.py quantum --seed-sweep --jobs 1
```

The runner reads the full MIT F1 configurations from
`../heartbeats_mit_half/studies/*_reservoir_mit_top_configs_f1.csv`.
For each size it chooses the best linear and SVM variants by mean validation F1
and uses the selected random forest configuration. It fits and tests each model
on the saved splits in `../../data/mitdb/half_normal/processed/mitdb_beats_normal.pkl` with a cap of 50,000 beats
per class per split.

Reservoir seeds 42 through 61 give 180 classical and 240 quantum evaluations.
Classical PCA and random forest use seed 42. Rerunning skips matching evaluations
with complete metrics and reports in this folder's `studies/` directory.
Run `plots/seed_robustness.ipynb` to see progress and macro-F1 results.

## Data and reproducibility

The `mit_normal/` package uses the shared `mit/` code from the sibling
`heartbeats_mit_half` experiment. Keep both directories together. The original
normal split lives in `data/mitdb/half_normal/source/mitdb_subclass_normal.pkl`
at the repository root.

Running `python generate_mitdb_heartbeats.py` overwrites the processed split.
Use the saved split to resume existing sweeps, since the runner checks file size
and modification time.

## Historical evaluations

The direct worker scripts and both batch launchers reproduce the original
accuracy-selected evaluations. These use this experiment's own
`studies/*_top_configs.csv` files. They append to
`studies/*_testing_results_weighted_subclass_normal.csv` and write reports to
`weighted_fragmentation_00_subclass_normal/`. The readout-only CSV retains its
historical `test_quantum` label. Run these commands only to repeat the evaluations.

```bash
python classical_subprocess_orchestrator.py
python subprocess_test_topconfigs_mit_quantum.py
```
