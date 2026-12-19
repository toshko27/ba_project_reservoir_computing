import json
import pickle
import re
from collections.abc import Sequence
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupKFold, KFold, train_test_split

from bioqrc.fileprocess import save_pred_traj
from bioqrc.metrics import (
    forecast_horizon,
    get_accuracy,
    get_f1_score,
    get_precision,
    get_recall,
    lyapunov_exp,
    td_error,
)
from bioqrc.readouts import AbstractReadoutLayer, LinearMC, RFReadout, SVMReadout
from bioqrc.utils import convert_to_density_sequence, normalize


def parameter_grid(hyperparams: dict[str, Sequence[Any]]):
    if len(hyperparams.keys()) != 2:
        raise ValueError("Grid can be only generatede for two hyperparameters.")

    keys = list(hyperparams.keys())
    values = [list(hyperparams[k]) for k in keys]
    for combo in product(*values):
        yield dict(zip(keys, combo))


def build_qrcj_model(params):
    from bioqrc.qrcmodels import QRCJ

    return QRCJ(
        n_qubits=params["n_qubits"],
        virtual_nodes=params["virtual_nodes"],
        tau=params["tau"],
        max_energy=params["max_energy"],
        data_dim=params["data_dim"],
        ranseed=params["ranseed"],
        beta=params.get("beta", 0),
    )


def build_eqx_spatial_qrc_model(params):
    from bioqrc.eqxmodels import QRCConfig, SpatialQRC, SpatialQRCRegressor

    config = QRCConfig(
        n_qubits=params["n_qubits"],
        input_dim=params["data_dim"],
        n_reservoirs=params["n_reservoirs"],
        virtual_nodes=params["virtual_nodes"],
        poly_degree=params["poly_degree"],
        tau=params["tau"],
        max_energy=params["max_energy"],
        beta=params["beta"],
        interaction_model=params.get("interaction_model", "xx"),
        local_field_scale=params.get("local_field_scale", 1.0),
        uniform_z_field=params.get("uniform_z_field", 0.0),
    )
    reservoir = SpatialQRC(config, ranseed=params["ranseed"])
    return SpatialQRCRegressor(reservoir)


def balanced_dataset(measurements, labels, b: int = 1, maxsize: int = 4000):
    x_dataset: list[np.ndarray] = []
    y_dataset: list[int] = []
    for idx, label in enumerate(labels):
        if label not in [0, b]:
            continue

        x = measurements[idx][:, :-1]
        # x = measurements[idx]

        if y_dataset.count(label) <= maxsize:
            x_dataset.append(x.reshape(-1))
            y_dataset.append(label)

    y_dataset = np.asarray(y_dataset)
    x_dataset = np.asarray(x_dataset)
    y_dataset[y_dataset == b] = 1
    return x_dataset, y_dataset


def build_dataset(
    measurements,
    labels,
    records,
    classes=None,
    maxsize: int = 2000,
    drop_last_column: bool = True,
    binary: bool = False,
    positive_class: int = None,
):
    x_dataset = []
    y_dataset = []
    g_dataset = []

    if classes is None:
        classes = sorted(set(labels))
    classes = set(classes)

    if binary:
        if positive_class is None:
            raise ValueError("positive_class must be provided when binary=True")
        if positive_class not in classes:
            raise ValueError("positive_class must be included in classes")

    class_counts = dict.fromkeys(classes, 0)

    for x, label, record_number in zip(measurements, labels, records):
        if label not in classes:
            continue

        if class_counts[label] >= maxsize:
            continue

        if drop_last_column:
            x = x[:, :-1]

        x_dataset.append(x.reshape(-1))

        if binary:
            y_dataset.append(1 if label == positive_class else 0)
        else:
            y_dataset.append(label)

        g_dataset.append(record_number)
        class_counts[label] += 1

    return np.asarray(x_dataset), np.asarray(y_dataset), np.asarray(g_dataset)


def build_readout_classifier(readout_name: str, **kwargs):
    if readout_name == "linear":
        return LinearMC(**kwargs)
    if readout_name == "linear_unscaled":
        return LinearMC(scale_inputs=False, **kwargs)
    if readout_name == "svm_scaled":
        return SVMReadout(scale_inputs=True, **kwargs)
    if readout_name == "svm_unscaled":
        return SVMReadout(scale_inputs=False, **kwargs)
    if readout_name == "rf":
        return RFReadout(**kwargs)
    raise ValueError(f"Unsupported readout: {readout_name}")


def kfold_crossval(
    readout_classifier: AbstractReadoutLayer,
    X: ArrayLike,
    y: ArrayLike,
    k: int = 10,
    splitter=None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Evaluate a readout layer model using k-fold cross-validation.

    Args:
        readout_classifier (AbstractReadoutLayer): The classifier to evaluate.
        X (ArrayLike): The design matrix of shape (n_samples, n_features).
        y (ArrayLike): The target values of shape (n_samples,).
        k (int, optional): Number of folds for the default KFold. Defaults to 10.
        splitter (optional): A sklearn-compatible CV splitter. When provided,
            its fold count and split method are used instead of the default KFold.

    Returns:
        Eight arrays of validation and training accuracy, F1, recall, and precision.
    """
    cv = splitter if splitter is not None else KFold(n_splits=k, shuffle=False)
    n_splits = cv.get_n_splits(X, y)
    val_accuracy = np.empty((n_splits,))
    train_accuracy = np.empty((n_splits,))
    val_f1_score = np.empty((n_splits,))
    train_f1_score = np.empty((n_splits,))
    val_recall = np.empty((n_splits,))
    train_recall = np.empty((n_splits,))
    val_precision = np.empty((n_splits,))
    train_precision = np.empty((n_splits,))
    print("Starting CV")
    for i, (train_index, val_index) in enumerate(cv.split(X, y)):
        X_train, X_val = X[train_index], X[val_index]
        y_train, y_val = y[train_index], y[val_index]

        readout_classifier = readout_classifier.fit(X_train, y_train)

        y_val_pred = readout_classifier.predict(X_val)
        y_train_pred = readout_classifier.predict(X_train)

        val_accuracy[i] = get_accuracy(y_val, y_val_pred)
        train_accuracy[i] = get_accuracy(y_train, y_train_pred)
        val_f1_score[i] = get_f1_score(y_val, y_val_pred)
        train_f1_score[i] = get_f1_score(y_train, y_train_pred)
        val_recall[i] = get_recall(y_val, y_val_pred)
        train_recall[i] = get_recall(y_train, y_train_pred)
        val_precision[i] = get_precision(y_val, y_val_pred)
        train_precision[i] = get_precision(y_train, y_train_pred)
        print(f"\rCV progress: {(i + 1) / n_splits * 100} %", end="")
    print("\nCV run is done!")
    return (
        val_accuracy,
        train_accuracy,
        val_f1_score,
        train_f1_score,
        val_recall,
        train_recall,
        val_precision,
        train_precision,
    )


def group_kfold_crossval(
    readout_classifier: AbstractReadoutLayer,
    X: ArrayLike,
    y: ArrayLike,
    groups: ArrayLike,
    k: int = 5,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Perform group k-fold cross-validation on the given dataset and readout classifier.
    Args:
        readout_classifier (AbstractReadoutLayer): The readout classifier to be trained and evaluated.
        X (ArrayLike): The input features of the dataset.
        y (ArrayLike): The target labels of the dataset.
        groups (ArrayLike): The group labels for each sample in the dataset.
        k (int, optional): The number of folds for cross-validation.
    Returns:
        A tuple containing the validation accuracy, training accuracy, validation F1 score,
        training F1 score, validation recall, training recall, validation precision, and training precision
        for each fold of the cross-validation.
    """
    groupkfold = GroupKFold(n_splits=k, shuffle=True, random_state=1)
    val_accuracy = np.empty((k,))
    train_accuracy = np.empty((k,))
    val_f1_score = np.empty((k,))
    train_f1_score = np.empty((k,))
    val_recall = np.empty((k,))
    train_recall = np.empty((k,))
    val_precision = np.empty((k,))
    train_precision = np.empty((k,))

    for i, (train_index, val_index) in enumerate(groupkfold.split(X, y, groups)):
        X_train, X_val = X[train_index], X[val_index]
        y_train, y_val = y[train_index], y[val_index]

        train_groups = set(groups[train_index])
        test_groups = set(groups[val_index])
        assert train_groups.isdisjoint(test_groups)  # sanity check

        readout_classifier = readout_classifier.fit(X_train, y_train)

        y_val_pred = readout_classifier.predict(X_val)
        y_train_pred = readout_classifier.predict(X_train)

        val_accuracy[i] = get_accuracy(y_val, y_val_pred)
        train_accuracy[i] = get_accuracy(y_train, y_train_pred)
        val_f1_score[i] = get_f1_score(y_val, y_val_pred)
        train_f1_score[i] = get_f1_score(y_train, y_train_pred)
        val_recall[i] = get_recall(y_val, y_val_pred)
        train_recall[i] = get_recall(y_train, y_train_pred)
        val_precision[i] = get_precision(y_val, y_val_pred)
        train_precision[i] = get_precision(y_train, y_train_pred)
        print(f"\rCV progress: {(i + 1) / k * 100} %", end="")
    print("\nCV run is done!")

    return (
        val_accuracy,
        train_accuracy,
        val_f1_score,
        train_f1_score,
        val_recall,
        train_recall,
        val_precision,
        train_precision,
    )


def build_comparison_df(base_results, test_results):
    comparison_rows = []
    for model_name, base_metrics in base_results.items():
        if model_name not in test_results:
            continue
        for metric_name, base_value in base_metrics.items():
            test_value = test_results[model_name][metric_name]
            comparison_rows.append(
                {
                    "model": model_name,
                    "metric": metric_name.replace("_", " ").title(),
                    "Baseline": base_value,
                    "QRC Test": test_value,
                    "delta": test_value - base_value,
                }
            )
    return pd.DataFrame(comparison_rows)


def sanity_check_metric(
    readout_classifier,
    X,
    y,
    groups,
    expected_val_accuracy: float = 0,
    expected_val_recall: float = 0,
    expected_val_precision: float = 0,
    expected_val_f1: float = 0,
    atol=0.001,
):
    print("Sanity check against expected values ...")
    (
        class_val_acc,
        _,
        class_val_f1,
        _,
        class_val_recall,
        _,
        class_val_precision,
        _,
    ) = group_kfold_crossval(
        readout_classifier=readout_classifier,
        X=X,
        y=y,
        groups=groups,
        k=10,
    )
    # Sanity check: print the average validation metrics across folds
    if expected_val_accuracy > 0:
        assert np.isclose(np.mean(class_val_acc), expected_val_accuracy, atol=0.01), (
            f"Expected val acc {expected_val_accuracy}, got {np.mean(class_val_acc):.4f}"
        )
    if expected_val_recall > 0:
        assert np.isclose(np.mean(class_val_recall), expected_val_recall, atol=0.01), (
            f"Expected val recall {expected_val_recall}, got {np.mean(class_val_recall):.4f}"
        )
    if expected_val_precision > 0:
        assert np.isclose(
            np.mean(class_val_precision), expected_val_precision, atol=0.01
        ), (
            f"Expected val precision {expected_val_precision}, got {np.mean(class_val_precision):.4f}"
        )
    if expected_val_f1 > 0:
        assert np.isclose(np.mean(class_val_f1), expected_val_f1, atol=0.01), (
            f"Expected val f1 {expected_val_f1}, got {np.mean(class_val_f1):.4f}"
        )
    print("Passed sanity check for SVM cross-validation metrics")


def evaluate_saved_best_config(train_path, test_path, readout_builder):
    with Path(test_path).open("rb") as handle:
        data_test = pickle.load(handle)

    with Path(train_path).open("rb") as handle:
        data_train = pickle.load(handle)

    labels_test = data_test["labels"]
    measurements_test = data_test["measurements"]
    records_test = data_test["record_numbers"]

    labels_train = data_train["labels"]
    measurements_train = data_train["measurements"]
    records_train = data_train["record_numbers"]

    X_train, y_train, groups_train = build_dataset(
        measurements_train,
        labels_train,
        records_train,
        classes=[0, 1],
        binary=True,
        maxsize=3000,
        positive_class=1,
        drop_last_column=True,
    )
    X_test, y_test, groups_test = build_dataset(
        measurements_test,
        labels_test,
        records_test,
        classes=[0, 1],
        binary=True,
        maxsize=3000,
        positive_class=1,
        drop_last_column=True,
    )

    classifier = (
        readout_builder(X_train.shape[1])
        if callable(readout_builder)
        else readout_builder
    )
    fitted_classifier = classifier.fit(X_train, y_train)
    y_pred = fitted_classifier.predict(X_test)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "groups_train": groups_train,
        "groups_test": groups_test,
        "accuracy": get_accuracy(y_test, y_pred),
        "precision": get_precision(y_test, y_pred),
        "recall": get_recall(y_test, y_pred),
        "f1_score": get_f1_score(y_test, y_pred),
    }


class PerSeriesMinMaxScaler(BaseEstimator, TransformerMixin):
    def __init__(self, feature_range=(-0.8, 0.8), eps=1e-12):
        self.feature_range = feature_range
        self.eps = eps

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X)
        xmin = X.min(axis=1, keepdims=True)
        xmax = X.max(axis=1, keepdims=True)
        scale = (self.feature_range[1] - self.feature_range[0]) / (
            xmax - xmin + self.eps
        )
        X_scaled = (X - xmin) * scale + self.feature_range[0]
        return X_scaled


class TimeSeriesGridSearch:
    def __init__(
        self,
        model,
        hyperparams,
        fixed_params,
        time_series,
        timeline,
        out_dir: str,
        train_size: float,
        lower_bound: float,
        upper_bound: float,
        prefix_file: str = "pred_traj",
        model_name: str = "qrc",
        model_factory=None,
    ):
        self.model = model
        self.hyperparams = hyperparams
        self.fixed_params = fixed_params
        self.time_series = time_series
        self.out_dir = out_dir
        self.train_size = train_size
        self.timeline = timeline
        # Normalization bounds for the time series
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        # Prefix for saved files and model name for file naming
        self.prefix_file = prefix_file
        self.model_name = model_name
        self.model_factory = model_factory

        self.prepared = False

    def _build_model(self, model_params):
        if self.model_factory is not None:
            return self.model_factory(model_params)
        return self.model(**model_params)

    @staticmethod
    def _unwrap_train_result(model, train_result):
        if isinstance(train_result, tuple):
            return train_result[0]
        return model

    @staticmethod
    def _unwrap_predict_result(model, predict_result):
        if isinstance(predict_result, tuple):
            return predict_result
        return model, predict_result

    @staticmethod
    def _normalize_prediction_shape(pred_traj):
        if pred_traj.ndim == 3 and pred_traj.shape[1] == 1:
            pred_traj = np.squeeze(pred_traj, axis=1)
        return pred_traj

    def prepare_data(self):
        """Prepares the time series data by normalizing it and splitting it into training and testing sets."""
        self.time_series_normalized = normalize(
            self.time_series,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
        )

        # Split the time series into training and testing sets
        self.train_series, self.test_series = train_test_split(
            self.time_series_normalized, test_size=1 - self.train_size, shuffle=False
        )
        # Convert the training series to density sequence for model training
        self.train_series_density = convert_to_density_sequence(self.train_series)
        self.test_input = np.expand_dims(self.test_series[0], axis=0)
        # Save the true trajectory for later comparison
        save_pred_traj(
            pred_traj=self.test_series,
            hyperparams={"system": "true"},
            timeline=self.timeline[len(self.test_series) :],
            out_dir_name=self.out_dir,
            prefix="true_traj",
            model="",
        )

        self.prepared = True

    def run(self):
        """Runs the grid search over the specified hyperparameters, trains the model, and saves the predicted trajectories."""
        if not self.prepared:
            self.prepare_data()

        number_of_runs = len(list(parameter_grid(self.hyperparams)))
        for idx, params in enumerate(parameter_grid(self.hyperparams)):
            print(f"Running with parameters: {params}")
            model_params = {**params, **self.fixed_params}
            qrc_model = self._build_model(model_params)

            # Train the model
            train_result = qrc_model.train(
                input_series=self.train_series_density[:-1],
                output_series=self.train_series[1:],
            )
            qrc_model = self._unwrap_train_result(qrc_model, train_result)

            # Predict the trajectory
            predict_result = qrc_model.predict(
                init_input=self.test_input, steps=len(self.test_series)
            )
            qrc_model, pred_traj = self._unwrap_predict_result(
                qrc_model, predict_result
            )
            if hasattr(pred_traj, "block_until_ready"):
                pred_traj.block_until_ready()
            pred_traj = np.asarray(pred_traj)
            pred_traj = self._normalize_prediction_shape(pred_traj)

            # Save the predicted trajectory
            save_pred_traj(
                pred_traj=pred_traj,
                timeline=self.timeline[len(self.test_series) :],
                hyperparams=model_params,
                out_dir_name=self.out_dir,
                prefix=self.prefix_file,
                model=self.model_name,
            )

            print(
                f"Progress: {(idx + 1) / number_of_runs * 100:.2f}%. Run with parameters: {params}"
            )
        print("All runs completed.")


class ExpAnalyzer:
    def __init__(self, results_dir: Path, y_true_file: Path):
        """Initializes the experiment analyzer with the results directory and true trajectory file.
        Args:
            results_dir: Path to the directory containing experiment results.
            y_true_file: Path to the .npz file containing the true trajectory and timeline.
        """
        self.results_dir = results_dir
        self.y_true_file = y_true_file

        self.y_true_path = self.results_dir / self.y_true_file
        self.y_true_data = np.load(self.y_true_path)
        self.y_true = normalize(self.y_true_data["traj"])
        self.timeline = self.y_true_data["times"]

    def extract_data(
        self,
        pattern: re.Pattern,
        error_threshold: float,
        t_min: float,
        t_max: float,
        prefix: str = "pred_traj_qrc_single_",
    ):
        """Extracts metrics and forecast horizons from experiment results.
        Args:
            pattern: Regex pattern to match result files.
            error_threshold: TD error threshold for forecast horizon.
            t_min: Minimum time for Lyapunov exponent calculation.
            t_max: Maximum time for Lyapunov exponent calculation.
            prefix: Prefix for result files to consider.
        Returns:
            DataFrame with extracted metrics and forecast horizons."""
        rows = []
        for file_path in self.results_dir.glob(f"{prefix}*.npz"):
            match = pattern.match(file_path.name)
            if not match:
                continue
            # Find corresponding config file
            cfg_path = file_path.with_name(f"config_{file_path.stem}.json")
            if not cfg_path.exists():
                raise FileNotFoundError(
                    f"Missing config: {cfg_path.name} for {file_path.name}"
                )

            with cfg_path.open("r", encoding="utf-8") as f:
                cfg = json.load(f)
            # Load trajectory and compute metrics
            data = np.load(file_path)
            traj = data["traj"]
            lexp, _, _, rq = lyapunov_exp(
                normalize(traj),
                dt=self.timeline[1] - self.timeline[0],
                t_min=t_min,
                t_max=t_max,
                plot=False,
            )
            # Compute forecast horizon based on TD error
            error_seq = td_error(self.timeline, normalize(traj), self.y_true)
            if np.min(traj) < -0.5 or np.max(traj) > 1.5:
                max_step = 0
            else:
                max_step = np.min(np.argwhere(error_seq >= error_threshold))

            forecast_lyap = forecast_horizon(
                max_step, self.timeline[1] - self.timeline[0], lexp
            )
            # Append results to rows
            rows.append(
                {
                    "virtual_nodes": cfg["virtual_nodes"],
                    "tau": cfg["tau"],
                    "beta": cfg["beta"],
                    "max_step": max_step,
                    "forecast_lyap": forecast_lyap,
                    "lyapunov_exp": lexp,
                    "r_squared": rq,
                }
            )
        # Create DataFrame from rows
        self.data = pd.DataFrame(rows)
        return self.data
