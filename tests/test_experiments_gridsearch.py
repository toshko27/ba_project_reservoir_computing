import json

import numpy as np

from bioqrc.eqxmodels import SpatialQRCRegressor
from bioqrc.experiments import (
    TimeSeriesGridSearch,
    build_eqx_spatial_qrc_model,
    build_qrcj_model,
)
from bioqrc.qrcmodels import QRCJ


class LegacyStubModel:
    def __init__(self, alpha, beta):
        self.alpha = alpha
        self.beta = beta
        self.train_calls = []
        self.predict_calls = []

    def train(self, input_series, output_series):
        self.train_calls.append((np.asarray(input_series), np.asarray(output_series)))
        return None

    def predict(self, init_input, steps):
        self.predict_calls.append((np.asarray(init_input), steps))
        return np.zeros((steps, 1, init_input.shape[-1]), dtype=np.float64)


class EqxStyleStubModel:
    def __init__(self, alpha, beta):
        self.alpha = alpha
        self.beta = beta
        self.train_calls = []
        self.predict_calls = []

    def train(self, input_series, output_series):
        self.train_calls.append((np.asarray(input_series), np.asarray(output_series)))
        updated = EqxStyleStubModel(self.alpha, self.beta)
        updated.train_calls = self.train_calls
        updated.predict_calls = self.predict_calls
        features = np.ones((len(input_series), 3), dtype=np.float64)
        return updated, features

    def predict(self, init_input, steps):
        self.predict_calls.append((np.asarray(init_input), steps))
        updated = EqxStyleStubModel(self.alpha, self.beta)
        updated.train_calls = self.train_calls
        updated.predict_calls = self.predict_calls
        pred = np.full((steps, init_input.shape[-1]), fill_value=self.alpha + self.beta)
        return updated, pred


def _load_saved_prediction(out_dir, model_name):
    files = sorted(out_dir.glob(f"pred_traj_{model_name}_*.npz"))
    assert len(files) == 1
    return np.load(files[0])


def test_gridsearch_supports_legacy_train_and_predict(tmp_path):
    trajectory = np.linspace(0.0, 1.0, 18).reshape(6, 3)
    timeline = np.arange(6, dtype=np.float64)
    search = TimeSeriesGridSearch(
        model=LegacyStubModel,
        hyperparams={"alpha": [1.0], "beta": [2.0]},
        fixed_params={},
        time_series=trajectory,
        timeline=timeline,
        out_dir=str(tmp_path),
        train_size=0.5,
        lower_bound=0.0,
        upper_bound=1.0,
        model_name="legacy",
    )

    search.run()

    saved = _load_saved_prediction(tmp_path, "legacy")
    assert saved["traj"].shape == (3, 3)


def test_gridsearch_supports_eqx_style_train_and_predict(tmp_path):
    trajectory = np.linspace(0.0, 1.0, 18).reshape(6, 3)
    timeline = np.arange(6, dtype=np.float64)
    search = TimeSeriesGridSearch(
        model=EqxStyleStubModel,
        hyperparams={"alpha": [1.0], "beta": [2.0]},
        fixed_params={},
        time_series=trajectory,
        timeline=timeline,
        out_dir=str(tmp_path),
        train_size=0.5,
        lower_bound=0.0,
        upper_bound=1.0,
        model_name="eqx_stub",
    )

    search.run()

    saved = _load_saved_prediction(tmp_path, "eqx_stub")
    assert saved["traj"].shape == (3, 3)
    assert np.allclose(saved["traj"], 3.0)


def test_gridsearch_uses_model_factory_with_merged_params(tmp_path):
    trajectory = np.linspace(0.0, 1.0, 18).reshape(6, 3)
    timeline = np.arange(6, dtype=np.float64)
    seen_params = []

    def build_model(params):
        seen_params.append(params.copy())
        return EqxStyleStubModel(params["alpha"], params["beta"])

    search = TimeSeriesGridSearch(
        model=None,
        model_factory=build_model,
        hyperparams={"alpha": [1.0], "beta": [2.0]},
        fixed_params={"extra": 7},
        time_series=trajectory,
        timeline=timeline,
        out_dir=str(tmp_path),
        train_size=0.5,
        lower_bound=0.0,
        upper_bound=1.0,
        model_name="factory",
    )

    search.run()

    assert seen_params == [{"alpha": 1.0, "beta": 2.0, "extra": 7}]


def test_gridsearch_normalizes_prediction_shape(tmp_path):
    trajectory = np.linspace(0.0, 1.0, 18).reshape(6, 3)
    timeline = np.arange(6, dtype=np.float64)
    search = TimeSeriesGridSearch(
        model=LegacyStubModel,
        hyperparams={"alpha": [1.0], "beta": [2.0]},
        fixed_params={},
        time_series=trajectory,
        timeline=timeline,
        out_dir=str(tmp_path),
        train_size=0.5,
        lower_bound=0.0,
        upper_bound=1.0,
        model_name="shape",
    )

    pred = np.zeros((3, 1, 3), dtype=np.float64)
    normalized = search._normalize_prediction_shape(pred)

    assert normalized.shape == (3, 3)


def test_gridsearch_eqx_regressor_smoke(tmp_path):
    trajectory = np.linspace(0.0, 1.0, 6).reshape(6, 1)
    timeline = np.arange(6, dtype=np.float64)

    search = TimeSeriesGridSearch(
        model=None,
        model_factory=build_eqx_spatial_qrc_model,
        hyperparams={"virtual_nodes": [2], "tau": [0.5]},
        fixed_params={
            "n_qubits": 2,
            "data_dim": 1,
            "n_reservoirs": 1,
            "poly_degree": 1,
            "max_energy": 1.0,
            "beta": 1e-6,
            "ranseed": 0,
        },
        time_series=trajectory,
        timeline=timeline,
        out_dir=str(tmp_path),
        train_size=0.5,
        lower_bound=0.0,
        upper_bound=1.0,
        model_name="eqx_spatial_qrc",
    )

    search.run()

    saved = _load_saved_prediction(tmp_path, "eqx_spatial_qrc")
    assert saved["traj"].shape == (3, 1)
    config_files = sorted(tmp_path.glob("config_pred_traj_eqx_spatial_qrc_*.json"))
    assert len(config_files) == 1
    with open(config_files[0], encoding="utf-8") as fh:
        config = json.load(fh)
    assert config["virtual_nodes"] == 2
    assert config["tau"] == 0.5


def test_build_qrcj_model_returns_qrcj_instance():
    model = build_qrcj_model(
        {
            "n_qubits": 4,
            "virtual_nodes": 2,
            "tau": 0.5,
            "max_energy": 1.0,
            "data_dim": 1,
            "ranseed": 0,
            "beta": 1e-6,
        }
    )

    assert isinstance(model, QRCJ)


def test_build_eqx_spatial_qrc_model_returns_regressor():
    model = build_eqx_spatial_qrc_model(
        {
            "n_qubits": 2,
            "data_dim": 1,
            "n_reservoirs": 1,
            "virtual_nodes": 2,
            "poly_degree": 1,
            "tau": 0.5,
            "max_energy": 1.0,
            "beta": 1e-6,
            "ranseed": 0,
        }
    )

    assert isinstance(model, SpatialQRCRegressor)


def test_build_eqx_spatial_qrc_model_threads_hamiltonian_options():
    model = build_eqx_spatial_qrc_model(
        {
            "n_qubits": 2,
            "data_dim": 1,
            "n_reservoirs": 1,
            "virtual_nodes": 2,
            "poly_degree": 1,
            "tau": 0.5,
            "max_energy": 1.0,
            "beta": 1e-6,
            "ranseed": 0,
            "interaction_model": "heisenberg",
            "local_field_scale": 0.5,
            "uniform_z_field": 0.2,
        }
    )

    assert model.reservoir.config.interaction_model == "heisenberg"
    assert model.reservoir.config.local_field_scale == 0.5
    assert model.reservoir.config.uniform_z_field == 0.2
    assert model.reservoir.config.input_dim == 1
