"""Reproduce the original accuracy-selected normal split evaluations."""


def classical():
    from mit.testing.classical import parse_worker_args, run_evaluation, transform_beats

    args = parse_worker_args("classical", normal_legacy=True)
    run_evaluation("classical", args, size=args.nodes, transform=transform_beats)


def quantum():
    from mit.testing.quantum import parse_worker_args, run_evaluation, transform_beats

    args = parse_worker_args("quantum", normal_legacy=True)
    run_evaluation("quantum", args, size=args.n_qubits, transform=transform_beats)


def readout():
    from mit.testing.readout import parse_worker_args, run_evaluation

    args = parse_worker_args("readout", normal_legacy=True)
    run_evaluation("readout", args)
