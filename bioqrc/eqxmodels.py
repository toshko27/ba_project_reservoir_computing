from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from sklearn.exceptions import NotFittedError

from bioqrc.readouts import LinearReadout
from bioqrc.utils import (
    convert_to_density_sequence,
    partial_trace_jnp,
    ridge_closed_form,
)

jax.config.update("jax_enable_x64", True)

CDTYPE = jnp.complex128
RDTYPE = jnp.float64
InteractionModel = Literal["xx", "heisenberg"]


@dataclass(frozen=True)
class HamiltonianCoefficients:
    local_z: np.ndarray
    pair_xx: np.ndarray
    pair_yy: np.ndarray | None = None
    pair_zz: np.ndarray | None = None


@dataclass(frozen=True)
class QRCConfig:
    n_qubits: int
    input_dim: int
    n_reservoirs: int
    virtual_nodes: int
    poly_degree: int
    tau: float
    max_energy: float = 1.0
    beta: float = 1e-6
    interaction_model: InteractionModel = "xx"
    local_field_scale: float = 1.0
    uniform_z_field: float = 0.0

    @property
    def dim(self) -> int:
        return 2**self.n_qubits


def hamiltonian_pair_count(n_qubits: int) -> int:
    return n_qubits * (n_qubits - 1) // 2


def hamiltonian_pair_indices(n_qubits: int) -> tuple[tuple[int, int], ...]:
    return tuple(
        (idx1, idx2) for idx1 in range(n_qubits) for idx2 in range(idx1 + 1, n_qubits)
    )


def _validate_interaction_model(interaction_model: str) -> None:
    if interaction_model not in {"xx", "heisenberg"}:
        raise ValueError(
            "interaction_model must be one of {'xx', 'heisenberg'}, got "
            f"{interaction_model!r}"
        )


def normalize_hamiltonian_coefficients(
    coeffs: HamiltonianCoefficients,
    n_qubits: int,
) -> HamiltonianCoefficients:
    expected_pairs = hamiltonian_pair_count(n_qubits)
    local_z = np.asarray(coeffs.local_z, dtype=np.float64)
    pair_xx = np.asarray(coeffs.pair_xx, dtype=np.float64)
    pair_yy = (
        np.zeros((expected_pairs,), dtype=np.float64)
        if coeffs.pair_yy is None
        else np.asarray(coeffs.pair_yy, dtype=np.float64)
    )
    pair_zz = (
        np.zeros((expected_pairs,), dtype=np.float64)
        if coeffs.pair_zz is None
        else np.asarray(coeffs.pair_zz, dtype=np.float64)
    )

    if local_z.shape != (n_qubits,):
        raise ValueError(f"local_z must have shape ({n_qubits},), got {local_z.shape}")
    if pair_xx.shape != (expected_pairs,):
        raise ValueError(
            f"pair_xx must have shape ({expected_pairs},), got {pair_xx.shape}"
        )
    if pair_yy.shape != (expected_pairs,):
        raise ValueError(
            f"pair_yy must have shape ({expected_pairs},), got {pair_yy.shape}"
        )
    if pair_zz.shape != (expected_pairs,):
        raise ValueError(
            f"pair_zz must have shape ({expected_pairs},), got {pair_zz.shape}"
        )

    return HamiltonianCoefficients(
        local_z=local_z,
        pair_xx=pair_xx,
        pair_yy=pair_yy,
        pair_zz=pair_zz,
    )


def stack_hamiltonian_coefficients(
    coeffs_per_reservoir: tuple[HamiltonianCoefficients, ...],
    n_qubits: int,
) -> HamiltonianCoefficients:
    normalized = tuple(
        normalize_hamiltonian_coefficients(coeffs, n_qubits)
        for coeffs in coeffs_per_reservoir
    )
    return HamiltonianCoefficients(
        local_z=np.stack([coeffs.local_z for coeffs in normalized], axis=0),
        pair_xx=np.stack([coeffs.pair_xx for coeffs in normalized], axis=0),
        pair_yy=np.stack([coeffs.pair_yy for coeffs in normalized], axis=0),
        pair_zz=np.stack([coeffs.pair_zz for coeffs in normalized], axis=0),
    )


def build_hamiltonian_from_ops(
    *,
    n_qubits: int,
    zops: jax.Array,
    xops: jax.Array,
    yops: jax.Array,
    coeffs: HamiltonianCoefficients,
    local_field_scale: float,
    uniform_z_field: float,
) -> jax.Array:
    hamiltonian = jnp.zeros(
        (*zops.shape[:-3], zops.shape[-1], zops.shape[-1]),
        dtype=CDTYPE,
    )

    local_coeffs = jnp.asarray(
        local_field_scale
        * (np.asarray(coeffs.local_z, dtype=np.float64) + uniform_z_field),
        dtype=CDTYPE,
    )
    pair_xx = jnp.asarray(coeffs.pair_xx, dtype=CDTYPE)
    pair_yy = jnp.asarray(coeffs.pair_yy, dtype=CDTYPE)
    pair_zz = jnp.asarray(coeffs.pair_zz, dtype=CDTYPE)

    for idx in range(n_qubits):
        hamiltonian = (
            hamiltonian + local_coeffs[..., idx, None, None] * zops[..., idx, :, :]
        )

    for pair_idx, (idx1, idx2) in enumerate(hamiltonian_pair_indices(n_qubits)):
        xx_interaction = xops[..., idx1, :, :] @ xops[..., idx2, :, :]
        yy_interaction = yops[..., idx1, :, :] @ yops[..., idx2, :, :]
        zz_interaction = zops[..., idx1, :, :] @ zops[..., idx2, :, :]
        hamiltonian = (
            hamiltonian
            + pair_xx[..., pair_idx, None, None] * xx_interaction
            + pair_yy[..., pair_idx, None, None] * yy_interaction
            + pair_zz[..., pair_idx, None, None] * zz_interaction
        )

    return hamiltonian


def sample_qrc_coefficients(
    n_qubits: int,
    max_energy: float,
    ranseed: int,
    *,
    interaction_model: InteractionModel = "xx",
) -> HamiltonianCoefficients:
    _validate_interaction_model(interaction_model)
    rng = np.random.RandomState(ranseed)
    expected_pairs = hamiltonian_pair_count(n_qubits)
    local_z = np.array(
        [(rng.rand() - 0.5) * 2 * max_energy for _ in range(n_qubits)],
        dtype=np.float64,
    )
    pair_terms = np.array(
        [(rng.rand() - 0.5) * 2 * max_energy for _ in range(expected_pairs)],
        dtype=np.float64,
    )

    if interaction_model == "heisenberg":
        return HamiltonianCoefficients(
            local_z=local_z,
            pair_xx=pair_terms.copy(),
            pair_yy=pair_terms.copy(),
            pair_zz=pair_terms.copy(),
        )

    zero_terms: np.ndarray = np.zeros((expected_pairs,), dtype=np.float64)
    return HamiltonianCoefficients(
        local_z=local_z,
        pair_xx=pair_terms,
        pair_yy=zero_terms,
        pair_zz=zero_terms.copy(),
    )


def sample_qrc_coefficients_batch(
    n_qubits: int,
    max_energy: float,
    n_reservoirs: int,
    ranseed: int,
    *,
    interaction_model: InteractionModel = "xx",
) -> tuple[HamiltonianCoefficients, ...]:
    if n_reservoirs < 1:
        raise ValueError(f"n_reservoirs must be >= 1, got {n_reservoirs}")
    return tuple(
        sample_qrc_coefficients(
            n_qubits,
            max_energy,
            ranseed + idx,
            interaction_model=interaction_model,
        )
        for idx in range(n_reservoirs)
    )


def polynomial_expand_features(features: jax.Array, degree: int) -> jax.Array:
    features = jnp.asarray(features, dtype=RDTYPE)
    if degree < -1 or degree == 0:
        raise ValueError(f"degree must be -1 or >= 1, got {degree}")
    if degree == -1:
        return jnp.concatenate(
            [features, jax.vmap(lambda x: jnp.kron(x, x))(features)], axis=-1
        )
    else:
        return jnp.concatenate(
            [features**power for power in range(1, degree + 1)], axis=-1
        )


class QuantumReservoir(eqx.Module):
    config: QRCConfig = eqx.field(static=True)
    dim: int = eqx.field(static=True)
    reservoir_units: int = eqx.field(static=True)
    ratio: float = eqx.field(static=True)
    coeffs: HamiltonianCoefficients = eqx.field(static=True)

    Zops: jax.Array
    Xops: jax.Array
    Yops: jax.Array
    P0op: jax.Array
    P1op: jax.Array
    first_rho: jax.Array
    last_rho: jax.Array
    hamiltonian: jax.Array
    unitary_operator: jax.Array

    def __init__(self, config: QRCConfig, coeffs: HamiltonianCoefficients):
        _validate_interaction_model(config.interaction_model)
        self.config = config
        self.dim = config.dim
        self.reservoir_units = config.n_qubits - config.input_dim
        self.ratio = float(config.tau) / float(config.virtual_nodes)
        self.coeffs = normalize_hamiltonian_coefficients(coeffs, config.n_qubits)

        zops, xops, yops, p0op, p1op = self._build_ops(config.n_qubits)
        self.Zops = zops
        self.Xops = xops
        self.Yops = yops
        self.P0op = p0op
        self.P1op = p1op

        rho0 = self._init_density(self.dim)
        self.first_rho = rho0
        self.last_rho = rho0

        hamiltonian = self._build_hamiltonian()
        self.hamiltonian = hamiltonian
        self.unitary_operator = jsp.linalg.expm(-1j * hamiltonian * self.ratio)

    @staticmethod
    def _kron_n(ops: list[jax.Array]) -> jax.Array:
        out = ops[0]
        for op in ops[1:]:
            out = jnp.kron(out, op)
        return out

    @classmethod
    def _build_ops(
        cls, n_qubits: int
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        identity = jnp.array([[1, 0], [0, 1]], dtype=CDTYPE)
        z_single = jnp.array([[1, 0], [0, -1]], dtype=CDTYPE)
        x_single = jnp.array([[0, 1], [1, 0]], dtype=CDTYPE)
        y_single = jnp.array([[0, -1j], [1j, 0]], dtype=CDTYPE)
        p0_single = jnp.array([[1, 0], [0, 0]], dtype=CDTYPE)
        p1_single = jnp.array([[0, 0], [0, 1]], dtype=CDTYPE)

        z_ops = []
        x_ops = []
        y_ops = []
        for target in range(n_qubits):
            z_factors = [
                z_single if qubit == target else identity for qubit in range(n_qubits)
            ]
            x_factors = [
                x_single if qubit == target else identity for qubit in range(n_qubits)
            ]
            y_factors = [
                y_single if qubit == target else identity for qubit in range(n_qubits)
            ]
            z_ops.append(cls._kron_n(z_factors))
            x_ops.append(cls._kron_n(x_factors))
            y_ops.append(cls._kron_n(y_factors))

        p0_factors = [p0_single] + [identity] * (n_qubits - 1)
        p1_factors = [p1_single] + [identity] * (n_qubits - 1)
        return (
            jnp.stack(z_ops, axis=0),
            jnp.stack(x_ops, axis=0),
            jnp.stack(y_ops, axis=0),
            cls._kron_n(p0_factors),
            cls._kron_n(p1_factors),
        )

    @staticmethod
    def _init_density(dim: int) -> jax.Array:
        rho = jnp.zeros((dim, dim), dtype=CDTYPE)
        return rho.at[0, 0].set(jnp.array(1.0 + 0.0j, dtype=CDTYPE))

    def _build_hamiltonian(self) -> jax.Array:
        return build_hamiltonian_from_ops(
            n_qubits=self.config.n_qubits,
            zops=self.Zops,
            xops=self.Xops,
            yops=self.Yops,
            coeffs=self.coeffs,
            local_field_scale=self.config.local_field_scale,
            uniform_z_field=self.config.uniform_z_field,
        )

    def step_forward(
        self,
        curr_rho: jax.Array,
        input_density: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        curr_rho = jnp.asarray(curr_rho, dtype=CDTYPE)
        input_density = jnp.asarray(input_density, dtype=CDTYPE)

        reservoir_rho = partial_trace_jnp(
            curr_rho,
            keep=[1],
            dims=[2**self.config.input_dim, 2**self.reservoir_units],
        )
        joint_rho = jnp.kron(input_density, reservoir_rho)

        unitary = self.unitary_operator
        unitary_dag = unitary.conj().T

        def virtual_step(rho: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
            rho = unitary @ rho @ unitary_dag
            measurements = jnp.real(jnp.einsum("qij,ji->q", self.Zops, rho))
            return rho, measurements

        next_rho, measurements = jax.lax.scan(
            virtual_step,
            joint_rho,
            xs=None,
            length=self.config.virtual_nodes,
        )
        return next_rho, measurements.reshape(-1)

    def feed_forward(
        self,
        input_sequence: jax.Array,
        init_rho: jax.Array,
    ) -> tuple[QuantumReservoir, jax.Array]:
        init_rho = jnp.asarray(init_rho, dtype=CDTYPE)
        input_sequence = jnp.asarray(input_sequence, dtype=CDTYPE)

        def scan_body(
            rho: jax.Array, input_density: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            next_rho, features = self.step_forward(rho, input_density)
            return next_rho, features

        last_rho, features = jax.lax.scan(scan_body, init_rho, input_sequence)
        bias = jnp.ones((features.shape[0], 1), dtype=RDTYPE)
        features = jnp.concatenate([features, bias], axis=1)

        new_self = eqx.tree_at(lambda model: model.last_rho, self, last_rho)
        return new_self, features

    def __call__(self, input_sequence: jax.Array) -> tuple[QuantumReservoir, jax.Array]:
        return self.feed_forward(input_sequence, init_rho=self.last_rho)


class SpatialQRC(eqx.Module):
    config: QRCConfig = eqx.field(static=True)
    dim: int = eqx.field(static=True)
    reservoir_units: int = eqx.field(static=True)
    ratio: float = eqx.field(static=True)

    Zops: jax.Array
    Xops: jax.Array
    Yops: jax.Array
    P0op: jax.Array
    P1op: jax.Array
    first_rho: jax.Array
    last_rho: jax.Array
    hamiltonian: jax.Array
    unitary_operator: jax.Array

    def __init__(
        self,
        config: QRCConfig,
        coeffs_per_reservoir: tuple[HamiltonianCoefficients, ...] | None = None,
        *,
        ranseed: int | None = None,
    ):
        _validate_interaction_model(config.interaction_model)
        if coeffs_per_reservoir is None:
            if ranseed is None:
                raise ValueError(
                    "Provide either coeffs_per_reservoir or ranseed to construct SpatialQRC."
                )
            coeffs_per_reservoir = sample_qrc_coefficients_batch(
                n_qubits=config.n_qubits,
                max_energy=config.max_energy,
                n_reservoirs=config.n_reservoirs,
                ranseed=ranseed,
                interaction_model=config.interaction_model,
            )
        elif ranseed is not None:
            raise ValueError("Provide coeffs_per_reservoir or ranseed, not both.")

        if len(coeffs_per_reservoir) != config.n_reservoirs:
            raise ValueError(
                "coeffs_per_reservoir must contain exactly "
                f"{config.n_reservoirs} entries, got {len(coeffs_per_reservoir)}"
            )

        self.config = config
        self.dim = config.dim
        self.reservoir_units = config.n_qubits - config.input_dim
        self.ratio = float(config.tau) / float(config.virtual_nodes)

        zops, xops, yops, p0op, p1op = QuantumReservoir._build_ops(config.n_qubits)
        self.Zops = jnp.broadcast_to(
            zops,
            (config.n_reservoirs, *zops.shape),
        )
        self.Xops = jnp.broadcast_to(
            xops,
            (config.n_reservoirs, *xops.shape),
        )
        self.Yops = jnp.broadcast_to(
            yops,
            (config.n_reservoirs, *yops.shape),
        )
        self.P0op = jnp.broadcast_to(
            p0op,
            (config.n_reservoirs, *p0op.shape),
        )
        self.P1op = jnp.broadcast_to(
            p1op,
            (config.n_reservoirs, *p1op.shape),
        )
        rho0 = QuantumReservoir._init_density(self.dim)
        self.first_rho = jnp.broadcast_to(
            rho0,
            (config.n_reservoirs, *rho0.shape),
        )
        self.last_rho = self.first_rho

        coeffs = stack_hamiltonian_coefficients(
            coeffs_per_reservoir,
            config.n_qubits,
        )
        self.hamiltonian = self._build_hamiltonian(coeffs)
        self.unitary_operator = jax.vmap(
            lambda h: jsp.linalg.expm(-1j * h * self.ratio)
        )(self.hamiltonian)

    @classmethod
    def from_seed(cls, config: QRCConfig, ranseed: int) -> SpatialQRC:
        return cls(config, ranseed=ranseed)

    def _build_hamiltonian(
        self,
        coeffs: HamiltonianCoefficients,
    ) -> jax.Array:
        return build_hamiltonian_from_ops(
            n_qubits=self.config.n_qubits,
            zops=self.Zops,
            xops=self.Xops,
            yops=self.Yops,
            coeffs=coeffs,
            local_field_scale=self.config.local_field_scale,
            uniform_z_field=self.config.uniform_z_field,
        )

    def _step_forward_one(
        self,
        curr_rho: jax.Array,
        input_density: jax.Array,
        unitary: jax.Array,
        zops: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        curr_rho = jnp.asarray(curr_rho, dtype=CDTYPE)
        input_density = jnp.asarray(input_density, dtype=CDTYPE)

        reservoir_rho = partial_trace_jnp(
            curr_rho,
            keep=[1],
            dims=[2**self.config.input_dim, 2**self.reservoir_units],
        )
        joint_rho = jnp.kron(input_density, reservoir_rho)
        unitary_dag = unitary.conj().T

        def virtual_step(rho: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
            rho = unitary @ rho @ unitary_dag
            measurements = jnp.real(jnp.einsum("qij,ji->q", zops, rho))
            return rho, measurements

        next_rho, measurements = jax.lax.scan(
            virtual_step,
            joint_rho,
            xs=None,
            length=self.config.virtual_nodes,
        )
        return next_rho, measurements.reshape(-1)

    def step_forward(
        self,
        curr_rho: jax.Array,
        input_density: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        curr_rho = jnp.asarray(curr_rho, dtype=CDTYPE)
        input_density = jnp.asarray(input_density, dtype=CDTYPE)
        return jax.vmap(
            self._step_forward_one,
            in_axes=(0, None, 0, 0),
        )(curr_rho, input_density, self.unitary_operator, self.Zops)

    def feed_forward(
        self,
        input_sequence: jax.Array,
        init_rho: jax.Array,
    ) -> tuple[SpatialQRC, jax.Array]:
        init_rho = jnp.asarray(init_rho, dtype=CDTYPE)
        input_sequence = jnp.asarray(input_sequence, dtype=CDTYPE)

        def scan_body(
            curr_rho_batch: jax.Array, input_density: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            next_rho_batch, features_batch = self.step_forward(
                curr_rho_batch,
                input_density,
            )
            return next_rho_batch, features_batch

        last_rho, features = jax.lax.scan(scan_body, init_rho, input_sequence)
        features = features.reshape(features.shape[0], -1)
        bias = jnp.ones((features.shape[0], 1), dtype=RDTYPE)
        features = jnp.concatenate([features, bias], axis=1)

        new_self = eqx.tree_at(lambda model: model.last_rho, self, last_rho)
        return new_self, features

    def __call__(self, input_sequence: jax.Array) -> tuple[SpatialQRC, jax.Array]:
        return self.feed_forward(input_sequence, init_rho=self.last_rho)


class SpatialQRCRegressor(eqx.Module):
    reservoir: SpatialQRC
    readout: LinearReadout
    output_dim: int = eqx.field(static=True)
    trained: bool

    def __init__(self, reservoir: SpatialQRC):
        base_feature_dim = (
            reservoir.config.n_reservoirs
            * reservoir.config.virtual_nodes
            * reservoir.config.n_qubits
            + 1
        )
        feature_dim = (
            base_feature_dim
            * reservoir.config.poly_degree
            * jnp.sign(reservoir.config.poly_degree)
        )
        output_dim = reservoir.config.input_dim
        self.reservoir = reservoir
        self.readout = LinearReadout(feature_dim=feature_dim, output_dim=output_dim)
        self.output_dim = output_dim
        self.trained = False

    def _expand_features(self, features: jax.Array) -> jax.Array:
        return polynomial_expand_features(features, self.reservoir.config.poly_degree)

    def _features(
        self,
        input_series: jax.Array,
        *,
        input_is_density: bool,
        reset_state: bool,
    ) -> tuple[SpatialQRC, jax.Array]:
        input_series = jnp.asarray(input_series)
        if not input_is_density:
            input_series = convert_to_density_sequence(input_series)

        reservoir = self.reservoir
        if reset_state:
            reservoir = eqx.tree_at(
                lambda model: model.last_rho,
                reservoir,
                reservoir.first_rho,
            )
        return reservoir(input_series)

    def train(
        self,
        input_series: jax.Array,
        output_series: jax.Array,
        *,
        input_is_density: bool = True,
        reset_state: bool = True,
    ) -> tuple[SpatialQRCRegressor, jax.Array]:
        updated_reservoir, features = self._features(
            input_series,
            input_is_density=input_is_density,
            reset_state=reset_state,
        )
        expanded_features = self._expand_features(features)
        targets = jnp.asarray(output_series, dtype=RDTYPE)
        weights = ridge_closed_form(
            expanded_features, targets, updated_reservoir.config.beta
        )

        updated_readout = eqx.tree_at(lambda model: model.W_out, self.readout, weights)
        updated_model = eqx.tree_at(
            lambda model: model.reservoir, self, updated_reservoir
        )
        updated_model = eqx.tree_at(
            lambda model: model.readout, updated_model, updated_readout
        )
        updated_model = eqx.tree_at(lambda model: model.trained, updated_model, True)
        return updated_model, expanded_features

    def _prediction_step(
        self,
        reservoir: SpatialQRC,
        input_step: jax.Array,
        *,
        input_is_density: bool,
    ) -> tuple[SpatialQRC, jax.Array]:
        if input_is_density:
            density_input = jnp.asarray(input_step, dtype=CDTYPE)
        else:
            coords = jnp.asarray(input_step, dtype=RDTYPE)
            if coords.ndim == 1:
                coords = coords[None, :]
            elif coords.ndim == 2 and coords.shape[0] == 1:
                pass
            else:
                raise ValueError(
                    "Coordinate input for prediction must have shape "
                    f"(data_dim,) or (1, data_dim), got {coords.shape}"
                )
            density_input = convert_to_density_sequence(coords)[0]

        next_reservoir, features = reservoir(density_input[None, ...])
        expanded_features = self._expand_features(features)
        prediction = self.readout(expanded_features)[0]
        return next_reservoir, prediction

    def predict(
        self,
        init_input: jax.Array,
        steps: int,
        *,
        input_is_density: bool = False,
    ) -> tuple[SpatialQRCRegressor, jax.Array]:
        if not self.trained:
            raise NotFittedError(
                "This model is not trained yet. Call before 'predict'!"
            )

        def scan_body(
            carry: tuple[jax.Array, jax.Array],
            _: None,
        ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
            curr_rho, input_step = carry
            reservoir = eqx.tree_at(
                lambda model: model.last_rho, self.reservoir, curr_rho
            )
            next_reservoir, prediction = self._prediction_step(
                reservoir,
                input_step,
                input_is_density=input_is_density,
            )
            return (next_reservoir.last_rho, prediction), prediction

        init_input = jnp.asarray(
            init_input,
            dtype=CDTYPE if input_is_density else RDTYPE,
        )
        if not input_is_density and init_input.ndim == 2 and init_input.shape[0] == 1:
            init_input = init_input[0]

        init_reservoir = eqx.tree_at(
            lambda model: model.last_rho, self.reservoir, self.reservoir.last_rho
        )
        next_reservoir, first_prediction = self._prediction_step(
            init_reservoir,
            init_input,
            input_is_density=input_is_density,
        )

        init_carry = (next_reservoir.last_rho, first_prediction)

        (last_rho, _), predictions = jax.lax.scan(
            scan_body, init=init_carry, xs=None, length=steps
        )
        updated_reservoir = eqx.tree_at(
            lambda model: model.last_rho, self.reservoir, last_rho
        )
        updated_model = eqx.tree_at(
            lambda model: model.reservoir, self, updated_reservoir
        )
        return updated_model, predictions
