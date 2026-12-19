import os
from dataclasses import replace

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
)

import equinox as eqx
import jax
import jax.numpy as jnp

from bioqrc.quantum_reservoir import QuantumReservoirConfig, SpatialQuantumReservoir
from bioqrc.utils import convert_to_density_sequence
from mit.data import normalize_quantum_beat
from mit.testing.common import require_csv_field
from mit.testing.evaluation import parse_worker_args, run_evaluation

BASE_RESERVOIR_CONFIG = QuantumReservoirConfig(
    n_qubits=1,
    input_dim=1,
    n_reservoirs=1,
    virtual_nodes=1,
    poly_degree=1,
    tau=1.0,
    beta=1e-11,
    max_energy=1.0,
    interaction_model="xx",
    local_field_scale=1.0,
    uniform_z_field=0.0,
)


def build_reservoir_config(row: dict[str, str]) -> QuantumReservoirConfig:
    return replace(
        BASE_RESERVOIR_CONFIG,
        n_qubits=int(require_csv_field(row, "n_qubits")),
        tau=float(require_csv_field(row, "tau")),
    )


@eqx.filter_jit
def get_measurements(
    config: QuantumReservoirConfig, normalized_record: jnp.ndarray, ranseed: int
):
    record_density = convert_to_density_sequence(normalized_record.reshape((-1, 1)))

    reservoir = SpatialQuantumReservoir(config, ranseed=ranseed)
    reservoir, measure = reservoir(record_density)

    return measure.reshape(-1)


def generate_reservoir_data(X_input, config: QuantumReservoirConfig, ranseed: int):
    normalized = jnp.asarray([normalize_quantum_beat(record) for record in X_input])
    measurements = jax.vmap(lambda x: get_measurements(config, x, ranseed))(normalized)
    return measurements


def transform_beats(X_train, X_test, config, reservoir_seed, pca_seed):
    """Generate reservoir measurements directly, without a PCA step."""
    reservoir_config = build_reservoir_config(config)
    train_measurements = generate_reservoir_data(
        X_train, config=reservoir_config, ranseed=reservoir_seed
    )
    print("Measurements of training set are done!")
    test_measurements = generate_reservoir_data(
        X_test, config=reservoir_config, ranseed=reservoir_seed
    )
    print("Measurements of testing set are done!")
    return train_measurements, test_measurements


def parse_args():
    return parse_worker_args("quantum")


def main():
    args = parse_args()
    run_evaluation("quantum", args, size=args.n_qubits, transform=transform_beats)


if __name__ == "__main__":
    main()
