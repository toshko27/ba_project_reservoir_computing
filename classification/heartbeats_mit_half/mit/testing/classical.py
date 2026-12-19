import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
)

import equinox as eqx
import jax
from sklearn.decomposition import PCA

from bioqrc.classical_reservoir import ClassicalReservoir, ClassicalReservoirConfig
from mit.data import scale_classical_beats
from mit.testing.common import require_csv_field
from mit.testing.evaluation import parse_worker_args, run_evaluation

BASE_CONFIG = {
    "input_dim": 1,
    "output_dim": 1,
    "connection_prob": 0.1,
}


@eqx.filter_jit
def generate_reservoir_data(X, reservoir):
    def run_one_record(record):
        record = record.reshape(-1, 1)
        _, states = reservoir(record)
        return states

    return jax.vmap(run_one_record)(X)


def build_reservoir(reservoir_kwargs: dict, nodes: int, seed: int = 42):
    config_kwargs = {**BASE_CONFIG, **reservoir_kwargs, "nodes": nodes}
    reservoir_config = ClassicalReservoirConfig(**config_kwargs)
    reservoir = ClassicalReservoir(config=reservoir_config, seed=seed)
    print("Building reservoir finished!")
    return reservoir


def transform_beats(X_train, X_test, config, reservoir_seed, pca_seed):
    X_train, X_test = scale_classical_beats(X_train, X_test)
    reservoir = build_reservoir(
        reservoir_kwargs={
            name: float(require_csv_field(config, name))
            for name in ("input_scaling", "bias_scaling", "spectral_radius")
        },
        nodes=int(require_csv_field(config, "nodes")),
        seed=reservoir_seed,
    )
    reservoir_train_states = generate_reservoir_data(X_train, reservoir)
    reservoir_test_states = generate_reservoir_data(X_test, reservoir)
    reservoir_train_states.block_until_ready()
    reservoir_test_states.block_until_ready()

    train_reshaped = reservoir_train_states.reshape(reservoir_train_states.shape[0], -1)
    test_reshaped = reservoir_test_states.reshape(reservoir_test_states.shape[0], -1)

    pca = PCA(n_components=200, svd_solver="randomized", random_state=pca_seed)
    train_transform = pca.fit_transform(train_reshaped)
    test_transform = pca.transform(test_reshaped)
    return train_transform, test_transform


def parse_args():
    return parse_worker_args("classical")


def main():
    args = parse_args()
    run_evaluation("classical", args, size=args.nodes, transform=transform_beats)


if __name__ == "__main__":
    main()
