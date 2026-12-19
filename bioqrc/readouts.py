import abc

import equinox as eqx
import jax
import jax.numpy as jnp
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from bioqrc.utils import ridge_closed_form

RDTYPE = jnp.float64


class AbstractReadoutLayer(eqx.Module, abc.ABC):
    @abc.abstractmethod
    def fit(self, x_data, y_data):
        raise NotImplementedError

    @abc.abstractmethod
    def predict(self, x_data):
        raise NotImplementedError


class LinearReadout(AbstractReadoutLayer):
    W_out: jax.Array
    output_dim: int
    trained: bool

    def __init__(self, feature_dim: int, output_dim: int):
        self.W_out = jnp.zeros((output_dim, feature_dim), dtype=RDTYPE)
        self.output_dim = output_dim
        self.trained = False

    def __call__(self, features: jax.Array) -> jax.Array:
        features = jnp.asarray(features, dtype=RDTYPE)
        return features @ self.W_out.T

    def fit(self, x_data, y_data, beta: float = 10):
        x_data = jnp.asarray(x_data, dtype=RDTYPE)
        y_data = jnp.asarray(y_data)

        if y_data.ndim == 1 and self.output_dim > 1:
            y_targets = jax.nn.one_hot(
                y_data.astype(jnp.int32), self.output_dim, dtype=RDTYPE
            )
        elif y_data.ndim == 1:
            y_targets = y_data.astype(RDTYPE).reshape(-1, 1)
        else:
            y_targets = y_data.astype(RDTYPE)

        W_matrix = jnp.asarray(
            ridge_closed_form(x_data, y_targets, beta=beta), dtype=RDTYPE
        )
        model = eqx.tree_at(lambda m: m.W_out, self, W_matrix)
        model = eqx.tree_at(lambda m: m.trained, model, True)
        return model

    def predict_scores(self, x_data):
        if not self.trained:
            raise NotFittedError("LinearReadout must be fitted before prediction.")
        x_data = jnp.asarray(x_data, dtype=RDTYPE)
        return x_data @ self.W_out.T

    def predict(self, x_data):
        scores = self.predict_scores(x_data)

        if self.output_dim > 1:
            return jnp.argmax(scores, axis=1)

        scores = scores.squeeze(-1)
        return (scores >= 0.5).astype(jnp.int32)


class LinearMC(AbstractReadoutLayer):
    ridge_pipeline: Pipeline
    trained: bool

    def __init__(
        self,
        beta: int = 10,
        scale_inputs: bool = True,
        class_weight: str = "balanced",
        **kwargs,
    ):
        self.ridge_pipeline = Pipeline(
            [
                (
                    "scaler",
                    StandardScaler() if scale_inputs else "passthrough",
                ),
                (
                    "ridge",
                    RidgeClassifier(alpha=beta, class_weight=class_weight, **kwargs),
                ),
            ]
        )
        self.trained = False

    def fit(self, x_data, y_data):
        self.ridge_pipeline.fit(x_data, y_data)
        model = eqx.tree_at(lambda m: m.trained, self, True)
        return model

    def predict(self, x_data):
        if not self.trained:
            raise NotFittedError("LinearMC must be fitted before prediction.")
        return self.ridge_pipeline.predict(x_data)


class SVMReadout(AbstractReadoutLayer):
    svm_pipeline: Pipeline
    kernel: str
    scale_inputs: bool
    trained: bool

    def __init__(
        self,
        kernel: str = "rbf",
        scale_inputs: bool = True,
        class_weight: str = "balanced",
        **svc_kwargs,
    ):
        self.kernel = kernel
        self.scale_inputs = scale_inputs
        self.svm_pipeline = Pipeline(
            [
                (
                    "scaler",
                    StandardScaler() if scale_inputs else "passthrough",
                ),
                ("svm", SVC(kernel=kernel, class_weight=class_weight, **svc_kwargs)),
            ]
        )
        self.trained = False

    def fit(self, x_data, y_data):
        self.svm_pipeline.fit(x_data, y_data)
        model = eqx.tree_at(lambda m: m.trained, self, True)
        return model

    def predict(self, x_data):
        if not self.trained:
            raise NotFittedError("SVMReadout must be fitted before prediction.")
        return self.svm_pipeline.predict(x_data)


class RFReadout(AbstractReadoutLayer):
    clf: RandomForestClassifier
    trained: bool

    def __init__(
        self,
        max_depth,
        n_estimators,
        min_samples_leaf,
        class_weight="balanced",
        random_state=42,
    ):
        self.clf = RandomForestClassifier(
            max_depth=int(max_depth),
            n_estimators=int(n_estimators),
            min_samples_leaf=int(min_samples_leaf),
            class_weight=class_weight,
            random_state=random_state,
        )
        self.trained = False

    def fit(self, X, y):
        self.clf.fit(X, y)
        model = eqx.tree_at(lambda m: m.trained, self, True)
        return model

    def predict(self, x_data):
        if not self.trained:
            raise ValueError("RFReadout must be fitted before prediction.")
        return self.clf.predict(x_data)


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
