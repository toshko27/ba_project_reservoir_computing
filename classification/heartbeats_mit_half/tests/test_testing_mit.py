"""Compatibility checks for MIT evaluation, using isolated study directories."""

import sys
from pathlib import Path

import numpy as np
import pytest

EXPERIMENT = Path(__file__).resolve().parents[1]


@pytest.fixture
def common(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from mit.testing import common as helpers

    monkeypatch.setattr(helpers, "STUDY_DIR", tmp_path / "studies")
    monkeypatch.setattr(helpers, "NORMAL_DIR", tmp_path / "normal")
    monkeypatch.setattr(helpers, "DATASET_PATH", tmp_path / "mitdb_beats.pkl")
    monkeypatch.setattr(helpers, "NORMAL_DATASET", tmp_path / "mitdb_beats_normal.pkl")
    helpers.STUDY_DIR.mkdir()
    (helpers.NORMAL_DIR / "studies").mkdir(parents=True)
    helpers.DATASET_PATH.write_bytes(b"half")
    helpers.NORMAL_DATASET.write_bytes(b"normal")
    return helpers


def test_f1_and_accuracy_select_from_their_own_files(common):
    stem = common.STUDY_DIR / "classical_reservoir_mit_top_configs"
    header = "readout,nodes,beta,mean_val_f1,val_accuracy\n"
    stem.with_suffix(".csv").write_text(
        header + "linear,100,1,0.8,0.7\nlinear_unscaled,100,2,0.6,0.9\n"
    )
    stem.with_name(stem.name + "_f1.csv").write_text(
        header + "linear,100,3,0.8,0.7\nlinear_unscaled,100,4,0.6,0.9\n"
        "linear,300,5,0.9,0.9\nlinear_unscaled,300,6,0.9,0.8\n"
    )
    f1 = common.load_top_configs("classical")
    legacy = common.load_top_configs("classical", f1=False)
    assert common.select_top_config(f1, "linear", 100)["beta"] == "3"
    assert common.select_top_config(legacy, "linear", 100, f1=False)["beta"] == "2"
    # Ties retain the first family member.
    assert common.select_top_config(f1, "linear", 300)["beta"] == "5"


def test_readout_only_config_has_no_size(common):
    (common.STUDY_DIR / "final_layer_mit_top_configs_f1.csv").write_text(
        "readout,mean_val_f1,C\nsvm_scaled,0.7,1\nsvm_unscaled,0.8,2.5\n"
    )
    configs = common.load_top_configs("readout")
    row = common.select_top_config(configs, "svm", None)
    assert row["readout"] == "svm_unscaled"
    assert common.readout_parameters(row) == {"C": 2.5}


def test_classifier_parameters_only(common):
    fields = {
        "beta": "1e-4",
        "C": "2",
        "n_estimators": "60",
        "max_depth": "3",
        "min_samples_leaf": "4",
    }
    assert common.readout_parameters(dict(fields, readout="linear")) == {"beta": 1e-4}
    assert common.readout_parameters({"readout": "linear", "beta": ""}) == {}
    params = common.readout_parameters(dict(fields, readout="rf"))
    assert params == {"n_estimators": 60, "max_depth": 3, "min_samples_leaf": 4}
    assert all(isinstance(value, int) for value in params.values())


@pytest.mark.parametrize(
    "model, size, prefix, suffix",
    [
        ("classical", 100, "classical", "linear_100_nodes_256_datasize"),
        ("quantum", 2, "quantum", "linear_256_datasize_n_qubits_2"),
        ("readout", None, "final_layer", "linear_256_datasize"),
    ],
)
def test_report_names(common, model, size, prefix, suffix):
    assert common.report_filenames(model, "linear", size, 256) == (
        f"{prefix}_classification_report_{suffix}.csv",
        f"{prefix}_confusion_matrix_{suffix}.png",
    )


@pytest.mark.parametrize("normal", [False, True])
def test_resume_requires_exact_identity_metrics_and_both_reports(common, normal):
    config = {"readout": "linear_unscaled", "nodes": "100", "beta": "0.5"}
    identity = common.run_identity("classical", config, 256, 43, normal=normal)
    dataset = common.NORMAL_DATASET if normal else common.DATASET_PATH
    stat = dataset.stat()
    assert identity == {
        **config,
        "test_name": "test_classical",
        "readout_family": "linear",
        "maxsize": "256",
        "split": dataset.name,
        "dataset_version": f"{stat.st_size}-{stat.st_mtime_ns}",
        "readout_seed": "42",
        "pca_seed": "42",
        "reservoir_seed": "43",
    }
    directory = common.reports_dir("classical", identity)
    root = common.NORMAL_DIR / "studies" if normal else common.STUDY_DIR
    assert directory.parent == root / "seed_sweep_reports/classical/linear/seed_43"
    directory.mkdir(parents=True)
    row = {**identity, **dict.fromkeys(common.METRICS, "0.7")}
    for name in common.report_filenames("classical", "linear", 100, 256):
        assert not common.completed_run("classical", row, identity)
        (directory / name).touch()
    assert common.completed_run("classical", row, identity)
    for key in ("test_f1", "beta", "dataset_version", "reservoir_seed", "maxsize"):
        assert not common.completed_run("classical", {**row, key: "nan"}, identity)


def test_sweep_replaces_only_matching_slot_and_preserves_single_run(common):
    config = {"readout": "rf", "n_qubits": "2"}
    scores = dict.fromkeys(common.METRICS, 0.6)
    common.save_f1_result("quantum", config, 256, 42, scores)
    for seed, f1 in [(42, 0.5), (43, 0.7), (42, 0.9)]:
        identity = common.run_identity("quantum", config, 256, seed)
        assert identity["pca_seed"] == ""
        common.save_result("quantum", identity, dict(scores, test_f1=f1))
    rows = common.read_csv(common.result_path("quantum"))
    assert sorted((r["reservoir_seed"], r["test_f1"]) for r in rows) == [
        ("42", "0.9"),
        ("43", "0.7"),
    ]
    (single,) = common.read_csv(common.result_path("quantum", sweep=False))
    assert single["seed"] == "42" and single["test_f1"] == "0.6"


def test_legacy_readout_appends_without_losing_historical_columns(common):
    path = common.STUDY_DIR / "final_layer_mit_top_configs_testing_results_weighted.csv"
    path.write_text("test_name,extra,test_accuracy\ntest_quantum,old,0.5\n")
    path.chmod(0o640)
    for score in (0.6, 0.7):
        common.append_legacy_result(
            "readout",
            {"readout": "linear", "beta": "1"},
            256,
            dict.fromkeys(common.METRICS, score),
        )
    assert path.stat().st_mode & 0o777 == 0o640
    rows = common.read_csv(path)
    assert [row["test_accuracy"] for row in rows] == ["0.5", "0.6", "0.7"]
    assert rows[0]["extra"] == "old"
    # Historical single-run readout results used this test name.
    assert rows[-1]["test_name"] == "test_quantum"


@pytest.fixture
def evaluation(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from mit.testing import evaluation

    return evaluation


def test_direct_worker_cli(evaluation, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["worker"])
    assert evaluation.parse_worker_args("classical").nodes == 100
    assert evaluation.parse_worker_args("quantum").n_qubits == 5
    args = evaluation.parse_worker_args("readout")
    assert (args.readout, args.seed, args.maxsize, args.f1) == (
        "linear",
        42,
        3000,
        False,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["worker", "--n_qubits", "3", "--normal-split", "--reservoir-seed", "47"],
    )
    args = evaluation.parse_worker_args("quantum")
    assert (args.n_qubits, args.normal_split, args.reservoir_seed) == (3, True, 47)


@pytest.mark.parametrize(
    "model, flags",
    [("classical", ["--normal-split"]), ("readout", ["--reservoir-seed", "44"])],
)
def test_invalid_sweep_cli(evaluation, monkeypatch, model, flags):
    monkeypatch.setattr(sys, "argv", ["worker", *flags])
    with pytest.raises(SystemExit) as exc:
        evaluation.parse_worker_args(model)
    assert exc.value.code == 2


def test_metrics_use_macro_averages(evaluation):
    metrics = evaluation.compute_metrics(
        np.array([0, 0, 0, 1, 2]), np.array([0, 0, 1, 1, 2])
    )
    assert metrics == pytest.approx(
        {
            "test_accuracy": 4 / 5,
            "test_precision": (1 + 1 / 2 + 1) / 3,
            "test_recall": (2 / 3 + 1 + 1) / 3,
            "test_f1": (4 / 5 + 2 / 3 + 1) / 3,
        }
    )


def test_normal_sweep_uses_selected_config_and_fixed_seeds(
    common, evaluation, monkeypatch
):
    (common.STUDY_DIR / "classical_reservoir_mit_top_configs_f1.csv").write_text(
        "readout,nodes,n_estimators,max_depth,min_samples_leaf,mean_val_f1\n"
        "rf,100,10,3,1,0.8\n"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "worker",
            "--normal-split",
            "--reservoir-seed",
            "0",
            "--seed",
            "99",
            "--readout",
            "rf",
        ],
    )
    args = evaluation.parse_worker_args("classical")
    split = {
        "beats": np.eye(3),
        "labels": [0, 1, 2],
        "record_numbers": [1, 2, 3],
    }

    def load(path):
        assert path == common.NORMAL_DATASET
        return split, split

    def transform(train, test, config, reservoir_seed, pca_seed):
        assert config["nodes"] == "100"
        assert (reservoir_seed, pca_seed) == (0, 42)
        return train, test

    build = evaluation.build_readout_classifier

    def classifier(readout, **params):
        assert readout == "rf"
        assert params["random_state"] == 42
        assert params["class_weight"] == "balanced"
        return build(readout, **params)

    monkeypatch.setattr(evaluation, "load_train_test_split", load)
    monkeypatch.setattr(evaluation, "build_readout_classifier", classifier)
    monkeypatch.setattr(evaluation.plt, "show", lambda: None)
    evaluation.run_evaluation("classical", args, size=args.nodes, transform=transform)
    (row,) = common.read_csv(common.result_path("classical", normal=True))
    config = common.load_top_configs("classical")[("rf", 100)]
    identity = common.run_identity("classical", config, args.maxsize, 0, normal=True)
    assert common.completed_run("classical", row, identity)
    assert not common.result_path("classical").exists()
