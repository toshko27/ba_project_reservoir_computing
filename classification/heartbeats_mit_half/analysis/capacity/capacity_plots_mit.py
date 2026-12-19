import argparse
import csv
import inspect
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mit.paths import STUDY_DIR

from bioqrc.classical_reservoir import ClassicalReservoir, ClassicalReservoirConfig
from bioqrc.quantum_reservoir import QuantumReservoirConfig, SpatialQuantumReservoir
from bioqrc.readouts import LinearMC, RFReadout, SVMReadout
from bioqrc.utils import convert_to_density_sequence

INT_FIELDS = {
    "trial_number",
    "n_qubits",
    "tau",
    "nodes",
    "n_estimators",
    "n_estimatitors",
    "max_depth",
    "min_samples_leaf",
}


def _parse_value(field_name, value):
    if value == "":
        return None
    if field_name in INT_FIELDS:
        return int(float(value))
    return float(value)


def extract_readout_hyperparameters(readout_name, csv_file):
    csv_path = Path(csv_file)

    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        matching_rows = [row for row in reader if row["readout"] == readout_name]

    if not matching_rows:
        raise ValueError(f"Readout '{readout_name}' was not found in {csv_path}.")

    extracted_trials = []

    for row in sorted(matching_rows, key=lambda item: int(item["trial_number"])):
        if {"n_qubits", "tau"}.issubset(row):
            hyperparameters = {
                "n_qubits": _parse_value("n_qubits", row["n_qubits"]),
                "tau": _parse_value("tau", row["tau"]),
            }
        elif {"nodes", "input_scaling", "bias_scaling", "spectral_radius"}.issubset(
            row
        ):
            hyperparameters = {
                "nodes": _parse_value("nodes", row["nodes"]),
                "input_scaling": _parse_value("input_scaling", row["input_scaling"]),
                "bias_scaling": _parse_value("bias_scaling", row["bias_scaling"]),
                "spectral_radius": _parse_value(
                    "spectral_radius", row["spectral_radius"]
                ),
            }
        else:
            raise ValueError(f"Unsupported CSV schema in {csv_path}.")

        if readout_name in {"linear", "linear_unscaled"} and row.get("beta"):
            hyperparameters["beta"] = _parse_value("beta", row["beta"])
        elif readout_name in {"svm", "svm_scaled", "svm_unscaled"} and row.get("C"):
            hyperparameters["C"] = _parse_value("C", row["C"])
        elif readout_name == "rf":
            estimator_field = "n_estimators"
            if not row.get(estimator_field):
                estimator_field = "n_estimatitors"

            hyperparameters["n_estimators"] = _parse_value(
                estimator_field, row[estimator_field]
            )
            hyperparameters["max_depth"] = _parse_value("max_depth", row["max_depth"])
            hyperparameters["min_samples_leaf"] = _parse_value(
                "min_samples_leaf", row["min_samples_leaf"]
            )

        extracted_trials.append(
            {
                "readout": readout_name,
                "trial_number": _parse_value("trial_number", row["trial_number"]),
                "hyperparameters": hyperparameters,
                "val_accuracy": _parse_value("val_accuracy", row["val_accuracy"]),
            }
        )

    return extracted_trials


def get_y_stm(delay=6, u=None, T=5000):
    y_stm = np.zeros(T)

    if delay == 0:
        y_stm[:] = u
    else:
        y_stm[delay:] = u[:-delay]

    return y_stm


def get_y_pc(delay=6, u=None, T=5000):
    y_pc = np.zeros(T)

    for t in range(delay, T):
        y_pc[t] = np.sum(u[t - delay : t + 1]) % 2

    return y_pc


def capacity_score(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    covariance = np.cov(y_true, y_pred)[0, 1]
    variance_true = np.var(y_true)
    variance_pred = np.var(y_pred)

    numerator = covariance**2
    denominator = variance_true * variance_pred
    return numerator / denominator if denominator != 0 else 0


def get_testing_outputs(config_kwargs, inputs_sequence, quantum: bool = True):
    reservoir_entries = inputs_sequence.reshape(-1, 1)
    if quantum:
        config_quantum = QuantumReservoirConfig(**config_kwargs)
        reservoir = SpatialQuantumReservoir(config_quantum, ranseed=42)
        reservoir_entries = convert_to_density_sequence(reservoir_entries)
        _, reservoir_output = reservoir.feed_forward(
            reservoir_entries, init_rho=reservoir.last_rho
        )
    else:
        config_classical = ClassicalReservoirConfig(**config_kwargs)
        reservoir = ClassicalReservoir(config_classical, seed=42)
        _, reservoir_output = reservoir.feed_forward(reservoir_entries)

    return reservoir_output


def compute_capacity_curve(
    u,
    X,
    target_fn,
    readout_fn,
    readout_configs,
    max_delay=15,
    washout=1000,
    train_len=3000,
):
    train_start = washout
    train_end = washout + train_len

    capacities = []

    for delay in range(1, max_delay + 1):
        y = target_fn(delay, u)

        X_train = X[train_start:train_end]
        y_train = y[train_start:train_end]

        X_test = X[train_end:]
        y_test = y[train_end:]

        readout = readout_fn(**readout_configs)
        readout = readout.fit(X_train, y_train)

        y_pred = readout.predict(X_test)

        C = capacity_score(y_test, y_pred)
        capacities.append(C)

    capacities = np.array(capacities)

    total_capacity = capacities.sum()

    return capacities, total_capacity


def filter_kwargs(func, configs):
    signature = inspect.signature(func)
    parameters = signature.parameters

    accepts_var_kwargs = any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()
    )
    if accepts_var_kwargs:
        return dict(configs)

    accepted_keys = {
        name
        for name, param in parameters.items()
        if param.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    return {key: value for key, value in configs.items() if key in accepted_keys}


def get_readout_class(readout_name):
    if readout_name == "linear" or readout_name == "linear_unscaled":
        return LinearMC
    elif readout_name in {"svm_scaled", "svm_unscaled"}:
        return SVMReadout
    elif readout_name == "rf":
        return RFReadout
    else:
        raise ValueError(f"Unsupported readout name: {readout_name}")


def get_readout_config(readout_name, config):
    if readout_name == "linear":
        return {"beta": config["beta"], "scale_inputs": True}
    elif readout_name == "linear_unscaled":
        return {"beta": config["beta"], "scale_inputs": False}
    elif readout_name == "svm_scaled":
        return {"C": config["C"], "scale_inputs": True}
    elif readout_name == "svm_unscaled":
        return {"C": config["C"], "scale_inputs": False}
    elif readout_name == "rf":
        return {
            "n_estimators": config["n_estimators"],
            "max_depth": config["max_depth"],
            "min_samples_leaf": config["min_samples_leaf"],
        }


def main_quantum(reservoir, readout, hyperparameters_all_trials):
    pc_capacity_accuracy_list = []
    stm_capacity_accuracy_list = []

    BASE_CONFIG = {
        "input_dim": 1,
        "n_reservoirs": 1,
        "virtual_nodes": 45,
        "poly_degree": 1,
    }

    for idx, config in enumerate(hyperparameters_all_trials):
        config_kwargs_reservoir = filter_kwargs(
            QuantumReservoirConfig, config["hyperparameters"]
        )
        full_config_reservoir = {**BASE_CONFIG, **config_kwargs_reservoir}
        reservoir_output = get_testing_outputs(full_config_reservoir, u, quantum=True)

        readout_layer_config = get_readout_config(
            config["readout"], config["hyperparameters"]
        )
        pc_capacity_curve, total_capacity = compute_capacity_curve(
            u,
            reservoir_output,
            get_y_pc,
            get_readout_class(config["readout"]),
            readout_layer_config,
        )
        pc_capacity_accuracy_list.append(
            {
                "total_capacity": total_capacity,
                "val_accuracy": config["val_accuracy"],
                "nqubits": config["hyperparameters"]["n_qubits"],
                "capacities_curve": pc_capacity_curve.tolist(),
            },
        )

        stm_capacity_curve, total_capacity = compute_capacity_curve(
            u,
            reservoir_output,
            get_y_stm,
            get_readout_class(config["readout"]),
            readout_layer_config,
        )
        stm_capacity_accuracy_list.append(
            {
                "total_capacity": total_capacity,
                "val_accuracy": config["val_accuracy"],
                "nqubits": config["hyperparameters"]["n_qubits"],
                "capacities_curve": stm_capacity_curve.tolist(),
            },
        )
        print(f"\rProcessed trial {idx + 1}/{len(hyperparameters_all_trials)}", end="")

    pc_capacities = [entry["total_capacity"] for entry in pc_capacity_accuracy_list]
    stm_capacities = [entry["total_capacity"] for entry in stm_capacity_accuracy_list]
    val_accuracies = [entry["val_accuracy"] for entry in pc_capacity_accuracy_list]
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(
        pc_capacities,
        stm_capacities,
        c=val_accuracies,
        cmap="viridis",
        edgecolor="k",
        s=75,
    )
    plt.colorbar(scatter, label="Validation Accuracy")
    plt.xlabel("PC Capacity")
    plt.ylabel("STM Capacity")
    plt.title(
        f"{reservoir.capitalize()}: PC vs STM Capacity Colored by Validation Accuracy"
    )
    plt.grid()
    plt.savefig(STUDY_DIR / f"{reservoir}_{readout}_capacity_scatter_plot.png", dpi=300)
    plt.show()


def main_classical(reservoir, readout, hyperparameters_all_trials):
    classical_pc_capacity_accuracy_list = []
    classical_stm_capacity_accuracy_list = []

    BASE_CONFIG_CLASSICAL = {
        "input_dim": 1,
        "output_dim": 1,
        "connection_prob": 0.1,
    }
    for idx, hyperparameters in enumerate(hyperparameters_all_trials):
        config_kwargs_reservoir = filter_kwargs(
            ClassicalReservoirConfig, hyperparameters["hyperparameters"]
        )
        full_config_reservoir = {**BASE_CONFIG_CLASSICAL, **config_kwargs_reservoir}
        reservoir_output = get_testing_outputs(full_config_reservoir, u, quantum=False)

        readout_layer_config = get_readout_config(
            hyperparameters["readout"], hyperparameters["hyperparameters"]
        )
        pc_capacity_curve, total_capacity = compute_capacity_curve(
            u,
            reservoir_output,
            get_y_pc,
            get_readout_class(hyperparameters["readout"]),
            readout_layer_config,
        )
        classical_pc_capacity_accuracy_list.append(
            {
                "total_capacity": total_capacity,
                "nodes": hyperparameters["hyperparameters"]["nodes"],
                "val_accuracy": hyperparameters["val_accuracy"],
                "capacities_curve": pc_capacity_curve.tolist(),
            },
        )

        stm_capacity_curve, total_capacity = compute_capacity_curve(
            u,
            reservoir_output,
            get_y_stm,
            get_readout_class(hyperparameters["readout"]),
            readout_layer_config,
        )
        classical_stm_capacity_accuracy_list.append(
            {
                "total_capacity": total_capacity,
                "nodes": hyperparameters["hyperparameters"]["nodes"],
                "val_accuracy": hyperparameters["val_accuracy"],
                "capacities_curve": stm_capacity_curve.tolist(),
            },
        )
        print(f"\rProcessed trial {idx + 1}/{len(hyperparameters_all_trials)}", end="")

    # countour plot, x-axis: pc capacity, y-axis: stm capacity, color: val_accuracy
    classical_pc_capacities = [
        entry["total_capacity"] for entry in classical_pc_capacity_accuracy_list
    ]
    classical_stm_capacities = [
        entry["total_capacity"] for entry in classical_stm_capacity_accuracy_list
    ]
    classical_val_accuracies = [
        entry["val_accuracy"] for entry in classical_pc_capacity_accuracy_list
    ]
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(
        classical_pc_capacities,
        classical_stm_capacities,
        c=classical_val_accuracies,
        cmap="viridis",
        edgecolor="k",
        s=50,
    )
    plt.colorbar(scatter, label="Validation Accuracy")
    plt.xlabel("PC Capacity")
    plt.ylabel("STM Capacity")
    plt.title(
        f"{reservoir.capitalize()}: PC vs STM Capacity Colored by Validation Accuracy"
    )
    plt.grid()
    plt.savefig(STUDY_DIR / f"{reservoir}_{readout}_capacity_scatter_plot.png", dpi=300)
    plt.show()

    # contour plot, x-axis: nodes, y-axis: total_capacity, color: val_accuracy, 100 nodes only
    for nodes in [100, 300, 500]:
        classical_pc_capacities = [
            entry["total_capacity"]
            for entry in classical_pc_capacity_accuracy_list
            if entry["nodes"] == nodes
        ]
        classical_val_accuracies = [
            entry["val_accuracy"]
            for entry in classical_pc_capacity_accuracy_list
            if entry["nodes"] == nodes
        ]
        classical_stm_capacities = [
            entry["total_capacity"]
            for entry in classical_stm_capacity_accuracy_list
            if entry["nodes"] == nodes
        ]
        plt.figure(figsize=(10, 6))
        scatter = plt.scatter(
            classical_pc_capacities,
            classical_stm_capacities,
            c=classical_val_accuracies,
            cmap="viridis",
            edgecolor="k",
            s=50,
        )
        plt.colorbar(scatter, label="Validation Accuracy")
        plt.xlabel("PC Capacity")
        plt.ylabel("STM Capacity")
        plt.title(
            f"{reservoir.capitalize()} ({nodes} nodes): PC Capacity vs STM Capacity Colored by Validation Accuracy"
        )
        plt.grid()
        plt.savefig(
            STUDY_DIR
            / f"{reservoir}_{readout}_capacity_nodes_{nodes}_scatter_plot.png",
            dpi=300,
        )
        plt.show()


def parser_args():
    parser = argparse.ArgumentParser(
        description="Compute capacity curves for reservoirs."
    )
    parser.add_argument(
        "--reservoir",
        type=str,
        default="quantum",
    )
    parser.add_argument(
        "--readout",
        type=str,
        default="linear",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parser_args()
    T = 5000
    delay = 6
    u = np.random.randint(0, 2, T)

    hyperparameters_all_trials = extract_readout_hyperparameters(
        args.readout,
        STUDY_DIR / f"{args.reservoir}_reservoir_mit_all_trials.csv",
    )

    if args.reservoir == "quantum":
        main_quantum(args.reservoir, args.readout, hyperparameters_all_trials)
    else:
        main_classical(args.reservoir, args.readout, hyperparameters_all_trials)
