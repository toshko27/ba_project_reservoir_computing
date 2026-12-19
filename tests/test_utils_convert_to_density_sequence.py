import jax
import numpy as np
from utils import convert_to_density_sequence_old, single_qubit_density_old

from bioqrc.utils import convert_to_density_sequence, single_qubit_density

rng = np.random.default_rng(42)
single_rand_sequence = rng.random(10)
rand_sequence = rng.random((10, 3))


def test_single_qubit_density():
    sqd_jit = jax.jit(single_qubit_density)

    for value in single_rand_sequence:
        out_np = single_qubit_density_old(value)
        out_jnp = single_qubit_density(value)
        assert np.allclose(out_np, out_jnp, atol=1e-16)

        out_jit = sqd_jit(value)
        assert np.allclose(out_np, out_jit, atol=1e-16)


def test_convert_to_density_sequence_3d():
    cds_jit = jax.jit(convert_to_density_sequence)

    for value in rand_sequence:
        value = value[None, :]
        out_np = convert_to_density_sequence_old(value)
        out_jnp = convert_to_density_sequence(value)
        assert np.allclose(out_np, out_jnp, atol=1e-16)

        out_jit = cds_jit(value)
        assert np.allclose(out_np, out_jit, atol=1e-16)
