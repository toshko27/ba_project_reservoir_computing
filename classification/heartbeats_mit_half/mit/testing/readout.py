import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
)

from mit.testing.evaluation import parse_worker_args, run_evaluation


def parse_args():
    return parse_worker_args("readout")


def main():
    args = parse_args()
    run_evaluation("readout", args)


if __name__ == "__main__":
    main()
