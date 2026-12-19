"""Shared setup and F1 reporting for the MIT half Optuna workers."""

import argparse
from pathlib import Path

import joblib

from bioqrc import studies
from bioqrc.selection import READOUT_CHOICES
from bioqrc.studies import (
    db_path_from_storage as db_path_from_storage,
    remove_existing_sqlite_files as remove_existing_sqlite_files,
)
from bioqrc.trial_metrics import record_trial_metrics as store_metrics
from mit.data import load_train_split
from mit.paths import DATASET_PATH, STUDY_DIR


def add_study_arguments(parser: argparse.ArgumentParser, default_study_name: str):
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--timeout", type=int)
    parser.add_argument("--study-name", default=default_study_name)
    parser.add_argument("--storage")
    parser.add_argument("--output-root", type=Path, default=STUDY_DIR)
    parser.add_argument("--readout", choices=READOUT_CHOICES, default="linear")
    parser.add_argument(
        "--cpus", type=int, default=min(2, max(1, joblib.cpu_count() - 1))
    )
    parser.add_argument("--seed", type=int, default=42)
    studies.add_storage_arguments(parser)


def prepare_sqlite_storage(args, base_config=None):
    return studies.prepare_sqlite_storage(args, base_config=base_config)


def record_trial_metrics(
    trial,
    readout_name,
    val_acc,
    train_acc,
    val_f1,
    train_f1,
    val_recall,
    train_recall,
    val_precision,
    train_precision,
):
    """Persist the historical trial attributes in group_kfold_crossval return order."""
    accuracy, recall, mean_val_f1 = store_metrics(
        trial,
        readout_name,
        val_acc,
        train_acc,
        val_f1,
        train_f1,
        val_recall,
        train_recall,
        val_precision,
        train_precision,
    )
    print(
        f"Completed trial {trial.number}: "
        f"val_accuracy={accuracy:.4f}, val_recall={recall:.4f}"
    )
    return mean_val_f1


def run_study(args, build_objective, *, base_config=None, **model_options):
    """Run a seeded, single-objective study with the worker's feature pipeline."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {DATASET_PATH}")

    study_dir, config_path, storage, db_path = prepare_sqlite_storage(args, base_config)
    train_split = load_train_split(DATASET_PATH)
    study = studies.create_seeded_study(args, storage)

    print(f"Using dataset: {DATASET_PATH}")
    print(f"Study folder: {study_dir}")
    if config_path is not None:
        print(f"Saved base config: {config_path}")
    print(f"Using readout: {args.readout}")
    print(f"Using storage: {storage}")
    print(f"Database path: {db_path}")
    print(f"Using study name: {args.study_name}")
    print(f"Existing trials in study: {len(study.trials)}")

    objective = build_objective(
        train_split=train_split,
        seed=args.seed,
        readout_name=args.readout,
        **model_options,
    )
    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout, n_jobs=1)

    print(f"Study complete. Total trials: {len(study.trials)}")
    for best_trial in study.best_trials:
        print(
            f"Best trial {best_trial.number}: "
            f"values={best_trial.values}, params={best_trial.params}"
        )
