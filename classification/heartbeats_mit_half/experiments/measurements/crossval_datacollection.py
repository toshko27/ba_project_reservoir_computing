import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from bioqrc.experiments import build_dataset, group_kfold_crossval
from bioqrc.readouts import LinearReadout, SVMReadout


def get_output_path(dir_path: Path, filename: str, add_backup_suffix: bool = True):
    output_path = dir_path / filename

    if add_backup_suffix and output_path.exists():
        print(f"File exists: {output_path}")
        backup_name = f"{output_path.stem}_backup{output_path.suffix}"
        output_path = dir_path / backup_name
        print(f"New file is: {output_path}")

    return output_path


def continue_yes_no(prompt: str = "Continue? [y/n]: "):
    while True:
        answer = input(prompt).strip().lower()
        if answer in {"y", "yes"}:
            return True
        elif answer in {"n", "no"}:
            return False
        else:
            print("Please enter 'y' or 'n'.")


nqubits = [2, 3, 4]
taus = [0.1, 1, 3, 5, 10, 15, 20, 25]

results = []

total_runs = len(taus) * len(nqubits)
current_run = 0


DIR_PATH = Path(__file__).resolve().parent / "dataset_fctfim_u0_maxenergy_dummy"
if not DIR_PATH.exists():
    raise FileNotFoundError(f"Results directory does not exits:{DIR_PATH}")

results_path = get_output_path(
    dir_path=DIR_PATH,
    filename="crossval_results_binary_classification.pkl",
)
summary_path = get_output_path(
    dir_path=DIR_PATH, filename="crossval_binary_classification_summary_per_metric.csv"
)

if continue_yes_no("Overwrite existing file? [y/n]: "):
    print("Continuing...")
else:
    print("Aborting...")
    exit(1)

for tau in taus:
    for nqubit in nqubits:
        print(f"Processing tau={tau}, nqubit={nqubit} ...")
        train_file = f"train_nqubit_{nqubit}_vnode_1_tau_{tau}.pkl"
        train_path = DIR_PATH / train_file

        with train_path.open("rb") as handle:
            train_data = pickle.load(handle)

        labels = np.asarray(train_data["labels"])
        measurements = np.asarray(train_data["measurements"])
        records = np.asarray(train_data["record_numbers"])

        X, y, groups = build_dataset(
            measurements,
            labels,
            records,
            classes=[0, 1],
            binary=True,
            maxsize=3000,
            positive_class=1,
            drop_last_column=True,
        )
        classifier_linear = LinearReadout(X.shape[1], 1)
        classifier_svm_scaled = SVMReadout(scale_inputs=True)
        classifier_svm_unscaled = SVMReadout(scale_inputs=False)
        print(
            f"Dataset built for tau={tau}, nqubit={nqubit}.\nStarting cross-validation..."
        )
        print("Linear Readout ... ")
        (
            linear_val_acc,
            linear_train_acc,
            linear_val_f1,
            linear_train_f1,
            linear_val_recall,
            linear_train_recall,
            linear_val_precision,
            linear_train_precision,
        ) = group_kfold_crossval(
            readout_classifier=classifier_linear,
            X=X,
            y=y,
            groups=groups,
            k=10,
        )

        results.append(
            {
                "tau": tau,
                "nqubit": nqubit,
                "readout_method": "linear",
                "val_acc": linear_val_acc,
                "train_acc": linear_train_acc,
                "val_f1": linear_val_f1,
                "train_f1": linear_train_f1,
                "val_precision": linear_val_precision,
                "train_precision": linear_train_precision,
                "val_recall": linear_val_recall,
                "train_recall": linear_train_recall,
            }
        )
        print("SVM Readout (scaled) ... ")
        (
            svm_scaled_val_acc,
            svm_scaled_train_acc,
            svm_scaled_val_f1,
            svm_scaled_train_f1,
            svm_scaled_val_recall,
            svm_scaled_train_recall,
            svm_scaled_val_precision,
            svm_scaled_train_precision,
        ) = group_kfold_crossval(
            readout_classifier=classifier_svm_scaled,
            X=X,
            y=y,
            groups=groups,
            k=10,
        )
        print("SVM Readout (unscaled) ... ")
        results.append(
            {
                "tau": tau,
                "nqubit": nqubit,
                "readout_method": "svm_scaled",
                "val_acc": svm_scaled_val_acc,
                "train_acc": svm_scaled_train_acc,
                "val_f1": svm_scaled_val_f1,
                "train_f1": svm_scaled_train_f1,
                "val_precision": svm_scaled_val_precision,
                "train_precision": svm_scaled_train_precision,
                "val_recall": svm_scaled_val_recall,
                "train_recall": svm_scaled_train_recall,
            }
        )

        (
            svm_unscaled_val_acc,
            svm_unscaled_train_acc,
            svm_unscaled_val_f1,
            svm_unscaled_train_f1,
            svm_unscaled_val_recall,
            svm_unscaled_train_recall,
            svm_unscaled_val_precision,
            svm_unscaled_train_precision,
        ) = group_kfold_crossval(
            readout_classifier=classifier_svm_unscaled,
            X=X,
            y=y,
            groups=groups,
            k=10,
        )
        results.append(
            {
                "tau": tau,
                "nqubit": nqubit,
                "readout_method": "svm_unscaled",
                "val_acc": svm_unscaled_val_acc,
                "train_acc": svm_unscaled_train_acc,
                "val_f1": svm_unscaled_val_f1,
                "train_f1": svm_unscaled_train_f1,
                "val_precision": svm_unscaled_val_precision,
                "train_precision": svm_unscaled_train_precision,
                "val_recall": svm_unscaled_val_recall,
                "train_recall": svm_unscaled_train_recall,
            }
        )
        current_run += 1
        progress = 100 * current_run / total_runs
        print(
            f"Progress: {current_run}/{total_runs} "
            f"({progress:.1f}%) | tau={tau}, nqubit={nqubit}"
        )

df_results = pd.DataFrame(results)
df_results.to_pickle(results_path)

group_cols = ["tau", "nqubit", "readout_method"]
metric_cols = [
    "val_acc",
    "train_acc",
    "val_f1",
    "train_f1",
    "val_precision",
    "train_precision",
    "val_recall",
    "train_recall",
]

df_summary_per_row = df_results[group_cols].copy()

for col in metric_cols:
    df_summary_per_row[f"{col}_mean"] = df_results[col].map(np.mean)
    df_summary_per_row[f"{col}_std"] = df_results[col].map(lambda x: np.std(x, ddof=1))


df_summary_per_row.to_csv(summary_path, index=False)
print("\nDone!")
