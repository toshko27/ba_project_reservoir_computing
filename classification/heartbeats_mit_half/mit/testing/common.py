"""Configuration selection and result storage for MIT testing and seed sweeps."""

import csv
import hashlib
import json
import math

from bioqrc.selection import READOUT_FAMILIES, READOUT_KEYS, readout_family
from bioqrc.sweeps import append_result
from mit.paths import DATASET_PATH, NORMAL_DATASET, NORMAL_DIR, SCRIPT_DIR, STUDY_DIR

FIXED_SEED = 42
DEFAULT_MAXSIZE = 50000
MODELS = {
    "classical": ("nodes", (100, 300, 500)),
    "quantum": ("n_qubits", (2, 3, 4, 5)),
}
CONFIG_STEMS = {
    "classical": "classical_reservoir_mit_top_configs",
    "quantum": "quantum_reservoir_mit_top_configs",
    "readout": "final_layer_mit_top_configs",
}
F1_CONFIG_STEMS = {model: f"{stem}_f1" for model, stem in CONFIG_STEMS.items()}
METRICS = ("test_accuracy", "test_recall", "test_precision", "test_f1")


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def require_csv_field(row, name):
    if row.get(name) in (None, ""):
        raise ValueError(f"Missing required CSV field {name!r} in top config row.")
    return row[name]


def readout_parameters(row):
    """Parse classifier parameters without changing the strings used for sweep IDs."""
    family = readout_family(require_csv_field(row, "readout"))
    params = {}
    for key in READOUT_KEYS[family]:
        if row.get(key) == "":
            continue
        value = float(require_csv_field(row, key))
        params[key] = int(value) if family == "rf" else value
    return params


def load_top_configs(model, *, f1=True, normal=False):
    size_field = MODELS[model][0] if model in MODELS else None
    stem = F1_CONFIG_STEMS[model] if f1 else CONFIG_STEMS[model]
    configs = {}
    directory = NORMAL_DIR / "studies" if normal and not f1 else STUDY_DIR
    for row in read_csv(directory / f"{stem}.csv"):
        size = int(require_csv_field(row, size_field)) if size_field else None
        configs[require_csv_field(row, "readout"), size] = row
    return configs


def select_top_config(configs, family, size, *, f1=True):
    candidates = [configs[(variant, size)] for variant in READOUT_FAMILIES[family]]
    if not f1 and len(candidates) == 1:
        return candidates[0]
    metric = "mean_val_f1" if f1 else "val_accuracy"
    return max(candidates, key=lambda row: float(require_csv_field(row, metric)))


def result_path(model, *, sweep=True, normal=False):
    directory = NORMAL_DIR / "studies" if normal else STUDY_DIR
    suffix = "_seed_sweep" if sweep else ""
    return directory / f"{F1_CONFIG_STEMS[model]}_testing_results_weighted{suffix}.csv"


def legacy_reports_dir(family, *, normal=False):
    if normal:
        return (
            NORMAL_DIR
            / "weighted_fragmentation_00_subclass_normal"
            / f"reporting_plots_{family}"
        )
    return (
        SCRIPT_DIR
        / "experiments"
        / "fragmentation"
        / "weighted_fragmentation_00"
        / f"reporting_plots_{family}"
    )


def f1_reports_dir(model, family, seed):
    return (
        STUDY_DIR
        / f"weighted_reporting_plots_{F1_CONFIG_STEMS[model]}_{family}"
        / f"seed_{seed}"
    )


def run_identity(model, config, maxsize, reservoir_seed, *, normal=False):
    dataset_path = NORMAL_DATASET if normal else DATASET_PATH
    dataset = dataset_path.stat()
    return {
        **config,
        "test_name": f"test_{model}",
        "readout_family": readout_family(config["readout"]),
        "maxsize": str(maxsize),
        "split": dataset_path.name,
        "dataset_version": f"{dataset.st_size}-{dataset.st_mtime_ns}",
        "readout_seed": str(FIXED_SEED),
        "pca_seed": str(FIXED_SEED) if model == "classical" else "",
        "reservoir_seed": str(reservoir_seed),
    }


def reports_dir(model, identity):
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    return (
        result_path(model, normal=identity["split"] == NORMAL_DATASET.name).parent
        / "seed_sweep_reports"
        / model
        / identity["readout_family"]
        / f"seed_{identity['reservoir_seed']}"
        / digest
    )


def completed_run(model, row, identity):
    if not all(row.get(field) == value for field, value in identity.items()):
        return False
    try:
        scores_present = all(math.isfinite(float(row[field])) for field in METRICS)
    except (KeyError, ValueError, TypeError):
        return False
    size_field, _ = MODELS[model]
    filenames = report_filenames(
        model, identity["readout_family"], identity[size_field], identity["maxsize"]
    )
    output_dir = reports_dir(model, identity)
    return scores_present and all((output_dir / name).is_file() for name in filenames)


def report_filenames(model, family, size, maxsize):
    if model == "classical":
        suffix = f"{family}_{size}_nodes_{maxsize}_datasize"
    elif model == "readout":
        model = "final_layer"
        suffix = f"{family}_{maxsize}_datasize"
    else:
        suffix = f"{family}_{maxsize}_datasize_n_qubits_{size}"
    return (
        f"{model}_classification_report_{suffix}.csv",
        f"{model}_confusion_matrix_{suffix}.png",
    )


def save_f1_result(model, config, maxsize, seed, metrics):
    identity = {
        **config,
        "test_name": f"test_{model}",
        "readout_family": readout_family(config["readout"]),
        "maxsize": str(maxsize),
        "seed": str(seed),
    }
    save_result(model, identity, metrics, sweep=False)


def save_result(model, identity, metrics, *, sweep=True):
    """Replace the matching run under a lock and publish the CSV atomically."""
    normal = identity.get("split") == NORMAL_DATASET.name
    path = result_path(model, sweep=sweep, normal=normal)
    seed_field = "reservoir_seed" if sweep else "seed"
    slot_fields = ["readout_family", "maxsize", seed_field]
    if model in MODELS:
        slot_fields.append(MODELS[model][0])
    result = {**identity, **{name: str(metrics[name]) for name in METRICS}}
    append_result(path, result, {name: result[name] for name in slot_fields})


def append_legacy_result(model, config, maxsize, metrics, *, normal=False):
    """Append accuracy-selected runs, preserving historical names and columns."""
    directory = NORMAL_DIR / "studies" if normal else STUDY_DIR
    suffix = "_subclass_normal" if normal else ""
    path = directory / f"{CONFIG_STEMS[model]}_testing_results_weighted{suffix}.csv"
    # The original readout-only CSV also used the test_quantum label.
    test_name = "test_quantum" if model == "readout" else f"test_{model}"
    row = {**config, "test_name": test_name, "maxsize": str(maxsize)}
    row.update({name: str(metrics[name]) for name in METRICS})
    append_result(path, row)
