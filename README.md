# Bio-QRC

Compare classical and quantum reservoirs with classifiers trained directly on
time series. The classification experiments use linear, random forest and SVM
readouts. Start with ECG200 to run a validation trial using only the files in
this repository.

## Install and test

Use Python 3.11 on Linux. Run these commands in a terminal.

```bash
git clone https://github.com/toshko27/ba_project_reservoir_computing.git
cd ba_project_reservoir_computing
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[classification,dev]"
python -m pytest -q -o addopts=""
```

For the analysis notebooks, also run `python -m pip install jupyterlab`.
Start `python -m jupyterlab` from the repository root and use the same Python
environment for the notebook kernel.

## Run one ECG200 trial

From the repository root, extract the bundled UCR archive and fit a linear
readout using five-fold cross-validation on the training split.

```bash
cd classification/ecg200
python extract_ecg200.py
python run_optuna_studies_ecg200.py readout --readouts linear --target-complete-trials 1 --output-root studies/quickstart
cd ../..
```

Extraction should print `(100, 96)` for both feature arrays. After training,
look for `Completed trials: 1`. Repeating the command should show `1/1 complete`.
The SQLite database goes under `classification/ecg200/studies/quickstart/`,
separate from the full studies. The trial score measures validation F1.
Follow the ECG200 guide below for held-out test scores and seed comparisons.

## Reproduce the classification experiments

Each guide starts in its own experiment directory. Paths beginning with
`data/` refer to the repository root. Supply the listed inputs before training.

| Experiment | Inputs needed |
| --- | --- |
| [ECG200](classification/ecg200/README.md) | The included archive. Run the extraction step once. |
| [Bonn EEG](classification/seizuredetect_bonn/README.md) | The five original signal sets or the processed EEG pickle. |
| [MIT-BIH half](classification/heartbeats_mit_half/README.md) | The original record split or the processed beat split. See the [split format](data/mitdb/half/README.md). |
| [MIT-BIH normal](classification/heartbeats_mit_half_normal/README.md) | The normal split and the classical and quantum F1 selections from MIT-BIH half. |
| [INCART half](classification/heartbeats_incart_half/README.md) | The 75 WFDB records or processed beats, plus three historical MIT accuracy configuration files. |

For ECG200, Bonn and MIT-BIH half, run the Optuna studies, export the
configurations with the highest mean validation F1, then evaluate them on the
test split. The study databases, selected CSVs and experiment outputs are local
artifacts. The extractor's `--verify` option compares existing CSVs with local
trials. A sweep dry run also needs the selected configurations.

For the robustness figures, run both reservoir sweeps and open the dataset's
seed robustness notebook. Each combination of reservoir size and readout
family uses 20 reservoir seeds (42–61). Expect 180 classical and 240 quantum
evaluations. The figures report class-1 F1 for ECG200 and macro F1 for Bonn
and MIT-BIH. The notebooks pair results by seed and apply Holm correction
across the size comparisons in each figure.

To repeat a particular run, keep the input split, SQLite studies, exported
configurations and reports together. Record the Git revision with
`git rev-parse HEAD` and the installed package versions with `python -m pip freeze`.
The dependency ranges allow different versions, so a fresh optimization can
select different configurations.
