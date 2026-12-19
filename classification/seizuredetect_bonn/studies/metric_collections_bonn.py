import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from bioqrc.classical_reservoir import ClassicalReservoir, ClassicalReservoirConfig
from bioqrc.quantum_reservoir import QuantumReservoirConfig, SpatialQuantumReservoir
from bioqrc.experiments import PerSeriesMinMaxScaler
from bioqrc.readouts import LinearMC, RFReadout, SVMReadout
from bioqrc.utils import convert_to_density_sequence, normalize


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bonn.paths import DATASET_PATH
from bonn.data import load_train_split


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


def fisher_state_separability(states, labels, standardize=True, eps=1e-12):
    X = np.asarray(states, dtype=float)
    y = np.asarray(labels)

    if standardize:
        X = StandardScaler().fit_transform(X)

    classes = np.unique(y)
    global_mean = X.mean(axis=0)

    between = 0.0
    within = 0.0

    for c in classes:
        Xc = X[y == c]
        mu_c = Xc.mean(axis=0)

        between += len(Xc) * np.sum((mu_c - global_mean) ** 2)
        within += np.sum((Xc - mu_c) ** 2)

    return float(between / (within + eps))


def effective_rank_roy_vetterli(states, standardize=True, eps=1e-12):
    """
    Effective rank of a reservoir state matrix following
    Roy & Vetterli (2007).
    """
    X = np.asarray(states, dtype=float)

    if X.ndim != 2:
        raise ValueError("states must be a 2D array of shape (n_samples, n_features).")

    if standardize:
        X = StandardScaler().fit_transform(X)

    singular_values = np.linalg.svd(X, compute_uv=False)

    total = np.sum(singular_values)
    if total <= eps:
        return 0.0

    p = singular_values / total

    entropy = -np.sum(p * np.log(p + eps))
    erank = np.exp(entropy)

    return float(erank)


@eqx.filter_jit
def get_measurements(
    config: QuantumReservoirConfig, normalized_record: jnp.ndarray, ranseed: int
):
    record_density = convert_to_density_sequence(normalized_record.reshape((-1, 1)))
    reservoir = SpatialQuantumReservoir(config, ranseed=ranseed)
    reservoir, measure = reservoir(record_density)
    return measure


def generate_reservoir_data_quantum(X_train, config_kwargs, ranseed: int):
    config = QuantumReservoirConfig(**config_kwargs)
    measurements = []
    for idx, record in enumerate(X_train):
        normalize_record = normalize(record, lower_bound=0.05, upper_bound=0.95)
        normalize_record = jnp.asarray(normalize_record)
        measure = get_measurements(config, normalize_record, ranseed)
        # already reshaping here, because no function to handle reshaping as with
        # the other dataset
        measurements.append(measure.reshape(-1))
        print(f"\r Progress {(idx + 1) / 4: .2f} %", end="")
    print(" ------ ")
    return np.asarray(measurements)


BASE_CONFIG_QUANTUM = {
    "input_dim": 1,
    "n_reservoirs": 1,
    "virtual_nodes": 1,
    "poly_degree": 1,
}


BASE_CONFIG_CLASSICAL = {
    "input_dim": 1,
    "output_dim": 1,
    "connection_prob": 0.1,
}


def collect_reservoir_configs(df_row: pd.Series, quantum: bool = True):
    if quantum:
        return {"n_qubits": df_row["n_qubits"], "tau": df_row["tau"]}
    else:
        return {
            "nodes": df_row["nodes"],
            "input_scaling": df_row["input_scaling"],
            "bias_scaling": df_row["bias_scaling"],
            "spectral_radius": df_row["spectral_radius"],
        }


def collect_readout_configs(df_row: pd.Series):
    if df_row["readout"] in ["linear_unscaled", "linear"]:
        if pd.isna(df_row["beta"]):
            return {"beta": 0.0}
        return {"beta": df_row["beta"]}
    elif df_row["readout"] == "rf":
        return {
            "n_estimators": df_row["n_estimators"],
            "max_depth": df_row["max_depth"],
            "min_samples_leaf": df_row["min_samples_leaf"],
        }
    elif df_row["readout"] in ["svm_scaled", "svm_unscaled"]:
        return {"C": df_row["C"]}
    else:
        raise ValueError(f"Unknown readout type: {df_row['readout']}")


def get_readout_class(readout_name):
    if readout_name == "linear" or readout_name == "linear_unscaled":
        return LinearMC
    elif readout_name in {"svm_scaled", "svm_unscaled"}:
        return SVMReadout
    elif readout_name == "rf":
        return RFReadout
    else:
        raise ValueError(f"Unsupported readout name: {readout_name}")


@eqx.filter_jit
def generate_reservoir_states(X, reservoir):
    def run_one_record(record):
        record = record.reshape(-1, 1)
        _, states = reservoir(record)
        return states

    return jax.vmap(run_one_record)(X)


def get_reservoir_data_classical(X_train, config_kwargs, seed: int = 42):
    config_kwargs = {**BASE_CONFIG_CLASSICAL, **config_kwargs}
    config = ClassicalReservoirConfig(**config_kwargs)
    reservoir = ClassicalReservoir(config, seed)
    scaler = PerSeriesMinMaxScaler(feature_range=(-0.8, 0.8))

    # Preprocess the data and generate reservoir states for the training set.
    X_train_beats = scaler.fit_transform(X_train)
    reservoir_states = generate_reservoir_states(X_train_beats, reservoir)
    reservoir_states_reshaped = reservoir_states.reshape(reservoir_states.shape[0], -1)

    # Apply PCA to reduce dimensionality before classification
    print("Applying PCA to reduce dimensionality of reservoir states...")
    pca = PCA(n_components=200, svd_solver="randomized", random_state=seed)
    transfrormed_states = pca.fit_transform(reservoir_states_reshaped)
    return transfrormed_states


if __name__ == "__main__":
    df_original = pd.read_csv("quantum_reservoir_bonn_all_trials.csv")
    df_new = df_original.copy()

    X_train, y_train = load_train_split(dataset_path=DATASET_PATH)

    parity_capacities = []
    stm_capacities = []
    fischer_scores = []
    effective_ranks = []

    for idx, row in df_original.iterrows():
        reservoir_config = collect_reservoir_configs(row)
        readout_config = collect_readout_configs(row)
        full_reservoir_config = {**BASE_CONFIG_QUANTUM, **reservoir_config}

        # PC/STM metrics
        training_len = 5000
        delay = 6
        u = np.random.randint(0, 2, training_len)
        pc_stm_outputs = get_testing_outputs(full_reservoir_config, u, quantum=True)
        pc_capacity_curve, total_pc_capacity = compute_capacity_curve(
            u=u,
            X=pc_stm_outputs,
            target_fn=get_y_pc,
            readout_fn=get_readout_class(row["readout"]),
            readout_configs=readout_config,
        )
        stm_capacity_curve, total_stm_capacity = compute_capacity_curve(
            u=u,
            X=pc_stm_outputs,
            target_fn=get_y_stm,
            readout_fn=get_readout_class(row["readout"]),
            readout_configs=readout_config,
        )

        parity_capacities.append(total_pc_capacity)
        stm_capacities.append(total_stm_capacity)

        # Measurements for fischer score and effective rank
        measurements = generate_reservoir_data_quantum(
            X_train, full_reservoir_config, ranseed=42
        )
        fischer_score = fisher_state_separability(measurements, y_train)
        effective_rank = effective_rank_roy_vetterli(measurements)

        fischer_scores.append(fischer_score)
        effective_ranks.append(effective_rank)
        print(f"Quantum Trial: {idx + 1}/{df_new.shape[0]} is done")

    df_new["parity_capacity"] = parity_capacities
    df_new["stm_capacity"] = stm_capacities
    df_new["fischer_score"] = fischer_scores
    df_new["effective_rank"] = effective_ranks

    df_new.to_csv("quantum_reservoir_bonn_all_trials_with_metrics.csv", index=False)

    df_classical_original = pd.read_csv("classical_reservoir_bonn_all_trials.csv")
    df_classical_new = df_classical_original.copy()
    fischer_scores_classical = []
    effective_ranks_classical = []
    pc_capacities_classical = []
    stm_capacities_classical = []

    for idx, row in df_classical_original.iterrows():
        reservoir_config = collect_reservoir_configs(row, quantum=False)
        readout_config = collect_readout_configs(row)
        full_reservoir_config = {**BASE_CONFIG_CLASSICAL, **reservoir_config}

        # PC/STM metrics
        training_len = 5000
        delay = 6
        u = np.random.randint(0, 2, training_len)
        pc_stm_outputs = get_testing_outputs(full_reservoir_config, u, quantum=False)
        pc_capacity_curve, total_pc_capacity = compute_capacity_curve(
            u=u,
            X=pc_stm_outputs,
            target_fn=get_y_pc,
            readout_fn=get_readout_class(row["readout"]),
            readout_configs=readout_config,
        )
        stm_capacity_curve, total_stm_capacity = compute_capacity_curve(
            u=u,
            X=pc_stm_outputs,
            target_fn=get_y_stm,
            readout_fn=get_readout_class(row["readout"]),
            readout_configs=readout_config,
        )

        pc_capacities_classical.append(total_pc_capacity)
        stm_capacities_classical.append(total_stm_capacity)

        # State vectors for fischer score and effective rank
        states_matrix = get_reservoir_data_classical(X_train, full_reservoir_config)

        fischer_score = fisher_state_separability(states_matrix, y_train)
        effective_rank = effective_rank_roy_vetterli(states_matrix)

        fischer_scores_classical.append(fischer_score)
        effective_ranks_classical.append(effective_rank)
        print(f"Classical Trial: {idx + 1}/{df_classical_new.shape[0]} is done")

    df_classical_new["parity_capacity"] = pc_capacities_classical
    df_classical_new["stm_capacity"] = stm_capacities_classical
    df_classical_new["fischer_score"] = fischer_scores_classical
    df_classical_new["effective_rank"] = effective_ranks_classical
    df_classical_new.to_csv(
        "classical_reservoir_bonn_all_trials_with_metrics.csv", index=False
    )
