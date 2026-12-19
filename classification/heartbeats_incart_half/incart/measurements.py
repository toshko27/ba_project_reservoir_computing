import json
import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import equinox as eqx
import jax.numpy as jnp
import joblib
import numpy as np

from bioqrc.quantum_reservoir import QuantumReservoirConfig, SpatialQuantumReservoir
from bioqrc.utils import convert_to_density_sequence, normalize

from .paths import LEGACY_SPLIT as PKL_PATH, MEASUREMENTS_DIR

SAMPLING_RATE = 360

N_CPUs = 4

drop_q = True
before = 90
after = 110

DEFAULT_CONFIG_KWARGS = {
    "n_qubits": 4,
    "input_dim": 1,
    "n_reservoirs": 1,
    "virtual_nodes": 1,
    "poly_degree": 1,
    "tau": 20,
    "beta": 1e-11,
}


@eqx.filter_jit
def get_measurements(config: QuantumReservoirConfig, normalized_record: jnp.array):
    record_density = convert_to_density_sequence(normalized_record.reshape((-1, 1)))
    reservoir = SpatialQuantumReservoir(config, ranseed=42)
    reservoir, measure = reservoir(record_density)
    return measure


def process_record(record, config_kwargs):
    beats = []
    labels = []
    measurements = []
    record_numbers = []
    config = QuantumReservoirConfig(**config_kwargs)

    signal = np.asarray(record["signal"])
    r_peaks = np.asarray(record["r_peaks"])
    categories = np.asarray(record["categories"])
    record_number = record["record"]

    for idx in range(len(r_peaks)):
        if drop_q and categories[idx] == 4:
            continue

        start = int(r_peaks[idx] - before)
        end = int(r_peaks[idx] + after)

        if start < 0 or end > len(signal):
            continue

        beat = signal[start:end]
        if len(beat) != before + after:
            continue

        beat = normalize(beat, lower_bound=0.05, upper_bound=0.95)
        measures = get_measurements(config, beat)

        beats.append(beat)
        measurements.append(np.asarray(measures))
        labels.append(int(categories[idx]))
        record_numbers.append(record_number)

    return {
        "record": record_number,
        "beats": beats,
        "measurements": measurements,
        "labels": labels,
        "record_numbers": record_numbers,
    }


def generate_reservoir_data(split_data, config_kwargs, max_workers=N_CPUs):
    beats = []
    labels = []
    measurements = []
    record_numbers = []
    mp_context = multiprocessing.get_context("spawn")

    worker_fn = partial(process_record, config_kwargs=config_kwargs)

    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=mp_context,
    ) as executor:
        results = executor.map(worker_fn, split_data)

        for i, result in enumerate(results, start=1):
            print(f"Finished record {result['record']} ({i}/{len(split_data)})")
            beats.extend(result["beats"])
            measurements.extend(result["measurements"])
            labels.extend(result["labels"])
            record_numbers.extend(result["record_numbers"])

    return {
        "beats": beats,
        "measurements": measurements,
        "labels": labels,
        "record_numbers": record_numbers,
    }


def main(config_kwargs, cpus=1, output_dir=MEASUREMENTS_DIR):
    with PKL_PATH.open("rb") as handle:
        train_data, test_data = pickle.load(handle)

    dataset = {"train": train_data, "test": test_data}

    for split_name, split_data in dataset.items():
        data = generate_reservoir_data(
            split_data,
            config_kwargs=config_kwargs,
            max_workers=cpus,
        )

        out_name = (
            f"{split_name}_nqubit_{config_kwargs['n_qubits']}"
            f"_vnode_{config_kwargs['virtual_nodes']}"
            f"_tau_{config_kwargs['tau']}.pkl"
        )

        with open((output_dir / out_name).as_posix(), "wb") as f:
            pickle.dump(data, f, protocol=4)


def cli():
    cpus = min(10, max(1, joblib.cpu_count() - 1))

    PATH = MEASUREMENTS_DIR / "bestconfigs_linear_incart"
    if PATH.exists():
        raise FileExistsError(f"Output path already exists: {PATH}")

    PATH.mkdir(parents=True, exist_ok=False)

    base_config = {
        "input_dim": 1,
        "n_reservoirs": 1,
        "virtual_nodes": 1,
        "poly_degree": 1,
        "beta": 1e-11,
        "max_energy": 1,
        "interaction_model": "xx",
        "local_field_scale": 1,
        "uniform_z_field": 0,
    }

    file_path = PATH / "base_config.json"
    file_path.write_text(json.dumps(base_config, indent=4))

    configs = [{"n_qubits": 2, "tau": 28}, {"n_qubits": 2, "tau": 7}]

    for config in configs:
        config_kwargs = {
            **base_config,
            "n_qubits": config["n_qubits"],
            "tau": config["tau"],
        }

        print("=" * 60)
        print(f"Running config: n_qubits={config['n_qubits']}, tau={config['tau']}")
        main(config_kwargs, cpus, PATH)

    print("Done!")


if __name__ == "__main__":
    cli()
