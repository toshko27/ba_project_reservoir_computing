from dataclasses import dataclass
from typing import Union

import equinox as eqx
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class RCConfig:
    input_dim: int
    output_dim: int
    nodes: int
    input_scaling: Union[float, jax.Array] = 1.0
    bias_scaling: float = 1.0
    spectral_radius: float = 0.95
    connection_prob: float = 0.1


class ProjectionLayer(eqx.Module):
    W: jax.Array
    bias: jax.Array
    use_bias: bool = eqx.field(static=True)

    def __init__(
        self,
        input_dim: int,
        out_dim: int,
        input_scaling: Union[float, jax.Array],
        key: jax.Array,
        bias_scaling: float = 1.0,
        use_bias: bool = True,
    ):
        key_w, key_b = jax.random.split(key, 2)

        self.use_bias = use_bias

        W0 = jax.random.uniform(
            key_w,
            shape=(out_dim, input_dim),
            minval=-1.0,
            maxval=1.0,
        )

        # Supports both:
        # scalar input_scaling: one global scale
        # vector input_scaling: one scale per input channel
        self.W = W0 * input_scaling

        self.bias = bias_scaling * jax.random.uniform(
            key_b,
            shape=(out_dim,),
            minval=-1.0,
            maxval=1.0,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        y = self.W @ x
        if self.use_bias:
            y = y + self.bias
        return y


class ReservoirLayer(eqx.Module):
    W_res: jax.Array
    rho: jax.Array

    def __init__(
        self,
        nodes: int,
        key: jax.Array,
        spectral_radius: float = 0.95,
        connection_prob: float = 0.1,
    ):
        key_connection, key_values = jax.random.split(key, 2)

        conn_random = jax.random.uniform(
            key_connection,
            shape=(nodes, nodes),
        )

        upper_mask = jnp.triu(
            conn_random < connection_prob,
            k=1,
        )
        mask = upper_mask | upper_mask.T

        random_weights = jax.random.uniform(
            key_values,
            shape=(nodes, nodes),
            minval=-1.0,
            maxval=1.0,
        )

        W_res = jnp.where(mask, random_weights, 0.0)

        eigvals = jnp.linalg.eigvals(W_res)
        rho = jnp.max(jnp.abs(eigvals))

        self.rho = rho
        self.W_res = jnp.where(
            rho > 0.0,
            W_res * (spectral_radius / rho),
            W_res,
        )

    def __call__(self, state: jax.Array) -> jax.Array:
        return self.W_res @ state


class ClassicalReservoir(eqx.Module):
    config: RCConfig = eqx.field(static=True)
    input_layer: ProjectionLayer
    reservoir_layer: ReservoirLayer
    state: jax.Array

    def __init__(self, config: RCConfig, seed: int = 42):
        key = jax.random.PRNGKey(seed)
        key_in, key_res = jax.random.split(key, 2)

        self.config = config

        self.input_layer = ProjectionLayer(
            input_dim=config.input_dim,
            out_dim=config.nodes,
            input_scaling=config.input_scaling,
            bias_scaling=config.bias_scaling,
            key=key_in,
            use_bias=True,
        )

        self.reservoir_layer = ReservoirLayer(
            nodes=config.nodes,
            key=key_res,
            spectral_radius=config.spectral_radius,
            connection_prob=config.connection_prob,
        )

        self.state = jnp.zeros((config.nodes,))

    def feed_forward(self, input_sequence: jax.Array):
        """Feeds an input sequence through the reservoir, returning the final state and the sequence
        of states. The readout layer is not included in this method."""

        if input_sequence.ndim == 1:
            input_sequence = input_sequence[None, :]
        elif input_sequence.ndim != 2:
            raise ValueError(
                "Input sequence must have shape "
                f"(input_dim,) or (time_steps, input_dim), "
                f"got {input_sequence.shape}"
            )

        def scan_body(state, x):
            new_state = jnp.tanh(self.input_layer(x) + self.reservoir_layer(state))
            return new_state, new_state

        last_state, states = jax.lax.scan(
            f=scan_body,
            init=self.state,
            xs=input_sequence,
        )

        reservoir = eqx.tree_at(
            lambda m: m.state,
            self,
            last_state,
        )

        return reservoir, states

    def __call__(self, sequence: jax.Array):
        return self.feed_forward(sequence)
