import string
from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import numpy.typing as npt
import scipy as sp

jax.config.update("jax_enable_x64", True)


def balanced_dataset(
    labels: npt.NDArray[np.int_],
    measurements: npt.NDArray[np.float64],
    maxsize: int = 2000,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int_]]:
    x_dataset: list[npt.NDArray[np.float64]] = []
    y_dataset: list[int] = []

    x_dataset, y_dataset = [], []
    for idx, label in enumerate(labels):
        if label not in [0, 1]:
            continue

        x = measurements[idx][:, :-1]

        if y_dataset.count(label) <= maxsize:
            x_dataset.append(x.reshape(-1))
            y_dataset.append(label)

    y_dataset = np.asarray(y_dataset)
    x_dataset = np.asarray(x_dataset)

    y_dataset[y_dataset == 0] = -1
    return x_dataset, y_dataset


def minmax_normalize(input, minvalue, maxvalue):
    """Nomralises the data to the uniform interval [0,1]."""
    X = np.asarray(input)
    normalized_input = np.divide(X - minvalue, (maxvalue - minvalue))
    return normalized_input


def normalize(data, lower_bound=0.0, upper_bound=1.0):
    """Nomralises the data to the an interval with custom bounds."""
    data = np.asarray(data)

    min_val = data.min()
    max_val = data.max()

    if min_val == max_val:
        return np.full_like(data, (lower_bound + upper_bound) / 2.0, dtype=np.float64)

    return lower_bound + (data - min_val) * (upper_bound - lower_bound) / (
        max_val - min_val
    )


def minmax_denormalize(input, minvalue, maxvalue):
    """Rescale the data the specified boundaries."""
    X = np.asarray(input)
    denormalized_input = minvalue + X * (maxvalue - minvalue)
    return denormalized_input


def single_qubit_density(x):
    x = jnp.asarray(jnp.clip(x, min=1e-32, max=1), dtype=jnp.float64)
    a = 1.0 - x
    c = jnp.sqrt(jnp.clip(x * a, min=1e-32, max=1))
    return jnp.array([[a, c], [c, x]], dtype=jnp.float64)


def convert_to_density_sequence(input_seq):
    """Transforms the original inputs sequence into a rho-matrix input sequence.
    (Suitable for reservoir injection)
    """
    input_seq = jnp.asarray(input_seq)
    n = int(input_seq.shape[1])

    letters = string.ascii_lowercase + string.ascii_uppercase
    if 2 * n > len(letters):
        raise ValueError("Too many qubits for available einsum labels.")

    row_lbls = letters[:n]
    col_lbls = letters[n : 2 * n]
    in_terms = [row_lbls[i] + col_lbls[i] for i in range(n)]
    eq = ",".join(in_terms) + "->" + "".join(row_lbls) + "".join(col_lbls)

    def build_one(row):
        mats = jax.vmap(single_qubit_density)(row)
        tens = jnp.einsum(eq, *[mats[i] for i in range(n)])
        dim = 1 << n
        return tens.reshape(dim, dim)

    return jax.vmap(build_one)(input_seq)


def random_density_matrix(dim: int):
    # Complex Ginibre matrix
    A = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    return rho


def nearest_neighbour_hamiltonian(model, ranseed=42):
    np.random.seed(seed=ranseed)
    model.hamiltonian = np.zeros((model.dim, model.dim))
    # Computing the local Z-field
    for idx in range(model.n_qubits):
        coeff = (np.random.rand() - 0.5) * 2 * model.max_energy
        model.hamiltonian += coeff * model.Zops[idx]

    # Computing the two body interactions
    for idx1 in range(model.n_qubits - 1):
        model.hamiltonian += model.Xops[idx1] @ model.Xops[idx1 + 1]

    model.ratio = 1 / float(model.virtual_nodes)
    model.Uop = sp.linalg.expm(-1.0j * model.hamiltonian * model.ratio)


def partial_trace(rho, keep, dims, optimize=False):
    # https://scicomp.stackexchange.com/questions/30052/calculate-partial-trace-of-an-outer-product-in-python
    """Calculate the partial trace

    rho_a = Tr_b(rho)

    Parameters
    ----------
    rho : 2D array
        Matrix to trace
    keep : array
        An array of indices of the spaces to keep after
        being traced. For instance, if the space is
        A x B x C x D and we want to trace out B and D,
        keep = [0,2]
    dims : array
        An array of the dimensions of each space.
        For instance, if the space is A x B x C x D,
        dims = [dim_A, dim_B, dim_C, dim_D]

    Returns
    -------
    rho_a : 2D array
        Traced matrix
    """
    keep = np.asarray(keep)
    dims = np.asarray(dims)
    Ndim = dims.size
    Nkeep = np.prod(dims[keep])

    idx1 = list(range(Ndim))
    idx2 = [Ndim + i if i in keep else i for i in range(Ndim)]
    rho_a = rho.reshape(np.tile(dims, 2))
    rho_a = np.einsum(rho_a, idx1 + idx2, optimize=optimize)
    return rho_a.reshape(Nkeep, Nkeep)


def partial_trace_jnp(rho, keep, dims, optimize=False):
    # https://scicomp.stackexchange.com/questions/30052/calculate-partial-trace-of-an-outer-product-in-python
    """Calculate the partial trace.
    Args:
        rho: 2D array, matrix to trace
        keep: array, An array of indices of the spaces to keep after being traced. For instance, if
            the space is A x B x C x D and we want to trace out B and D, keep = [0,2]
        dims: array, An array of the dimensions of each space. For instance, if the space is A x B
            x C x D, dims = [dim_A, dim_B, dim_C, dim_D]
    Returns:
        rho_a: 2D array, traced matrix

    """
    keep_set = set(keep)
    dims = tuple(int(d) for d in dims)
    N = len(dims)
    ntrace = N - sum(1 for i in range(N) if i in keep_set)
    nkeep = N - ntrace
    letters = string.ascii_lowercase + string.ascii_uppercase
    if ntrace + 2 * nkeep > len(letters):
        raise ValueError("Too many subsystems for available einsum labels.")
    trace_labels = list(letters[:ntrace])
    keep_row_labels = list(letters[ntrace : ntrace + nkeep])
    keep_col_labels = list(letters[ntrace + nkeep : ntrace + 2 * nkeep])
    row_labels = [None] * N
    col_labels = [None] * N
    t = kr = kc = 0
    for i in range(N):
        if i in keep_set:
            row_labels[i] = keep_row_labels[kr]
            col_labels[i] = keep_col_labels[kc]
            kr += 1
            kc += 1
        else:
            lab = trace_labels[t]
            row_labels[i] = lab
            col_labels[i] = lab
            t += 1
    in_sub = "".join(row_labels + col_labels)
    out_sub = "".join(
        [row_labels[i] for i in range(N) if i in keep_set]
        + [col_labels[i] for i in range(N) if i in keep_set]
    )
    rho_r = jnp.reshape(rho, dims + dims)
    rho_a = jnp.einsum(f"{in_sub}->{out_sub}", rho_r, optimize=optimize)
    Nkeep = 1
    for i in range(N):
        if i in keep_set:
            Nkeep *= dims[i]
    return jnp.reshape(rho_a, (Nkeep, Nkeep))


@partial(jax.jit, static_argnames=["data_dim", "reservoir_units", "virtual_nodes"])
def feed_forward_single_reservoir(
    Uop: jnp.ndarray,
    Zops: list[jnp.ndarray],
    rho: jnp.ndarray,
    input_series: jnp.ndarray,
    data_dim: int,
    reservoir_units: int,
    virtual_nodes: int,
):
    """Feed forward a sequence of inputs through a single quantum reservoir and collect the
    measurements.
    Args:
        Uop: Unitary operator representing the reservoir dynamics.
        Zops: List of measurement operators.
        rho: Initial density matrix of the reservoir.
        input_series: Sequence of input states to be fed into the reservoir.
        data_dim: Dimension of the input data.
        reservoir_units: Number of qubits in the reservoir.
        virtual_nodes: Number of virtual nodes (time steps) to evolve the reservoir for each
        input step.
    Returns:
        last_rho: Final density matrix of the reservoir after processing the input sequence.
        full_measurements: Collected measurements for each input step, including a bias term.
    """
    Uop = jnp.asarray(Uop)
    Uop_dag = Uop.conj().T
    Zops = jnp.asarray(Zops)
    rho = jnp.asarray(rho)
    input_sequence = jnp.asarray(input_series)

    def step_forward(curr_rho, input_step):
        # introducing novel data into the system
        reservoir_rho = partial_trace_jnp(
            curr_rho, keep=[1], dims=[2**data_dim, 2**reservoir_units]
        )
        joint_rho = jnp.kron(input_step, reservoir_rho)

        # Time evolution and measurement for virtual nodes
        def scan_body(carry, _):
            next_rho = Uop @ carry @ Uop_dag
            measurements = jnp.real(jnp.einsum("qij,ji->q", Zops, next_rho))
            return next_rho, measurements

        # Scan over virtual nodes to evolve the reservoir and collect measurements
        last_rho, measurements = jax.lax.scan(
            scan_body, joint_rho, xs=None, length=virtual_nodes
        )
        return last_rho, measurements.reshape(-1)

    # Scan over the input sequence to feed it through the reservoir and collect measurements
    last_rho, full_measurements = jax.lax.scan(
        step_forward, init=rho, xs=input_sequence
    )
    # Add bias term to measurements
    bias = jnp.ones((full_measurements.shape[0], 1), dtype=full_measurements.dtype)
    full_measurements = jnp.concatenate([full_measurements, bias], axis=1)
    return last_rho, full_measurements


def predictor_single_reservoir(
    Uop: jnp.ndarray,
    Zops: list[jnp.ndarray],
    W_out: jnp.ndarray,
    data_dim: int,
    reservoir_units: int,
    virtual_nodes: int,
    sequence_length: int,
):
    virtual_nodes = int(virtual_nodes)

    @jax.jit
    def prediction_step(rho, input_step):
        """Predict the next step in the sequence given the current density matrix and input step.
        Args:
           rho: Current density matrix of the quantum reservoir.
           input_step: The current input step to be fed into the reservoir.
        Returns:
           Updated density matrix and the predicted output for the next step."""
        density_input = convert_to_density_sequence(input_step)
        rho, X = feed_forward_single_reservoir(
            Uop=Uop,
            Zops=Zops,
            rho=rho,
            input_series=density_input,
            data_dim=data_dim,
            reservoir_units=reservoir_units,
            virtual_nodes=virtual_nodes,
        )
        result = X @ W_out.T
        return rho, jnp.atleast_2d(result)

    @jax.jit
    def run(curr_rho, input_step):
        """Run the prediction for a sequence of steps starting from the current density matrix and
        input step.
        Args:
            curr_rho: Initial density matrix of the quantum reservoir.
            input_step: The initial input step to be fed into the reservoir.
        Returns:
            Final density matrix after processing the sequence and the predicted outputs for each
            step in the sequence."""
        rho, pred = prediction_step(curr_rho, input_step)

        def scan_body(carry, _):
            rho, prev_pred = carry
            rho, pred = prediction_step(rho, prev_pred)
            return (rho, pred), pred

        (rho, _), outputs = jax.lax.scan(
            f=scan_body, init=(rho, pred), xs=None, length=sequence_length
        )
        return rho, outputs

    return run


@jax.jit
def ridge_closed_form(X: jax.Array, Y: jax.Array, beta: float = 0):
    n, d = X.shape
    XTX = X.T @ X
    XTY = X.T @ Y
    A = XTX + beta * jnp.eye(d, dtype=X.dtype)
    W_T = jnp.linalg.solve(A, XTY)
    return W_T.T


@jax.jit
def ridge_cholesky(X: jax.Array, Y: jax.Array, alpha: float = 0):
    """Ridge regression using Cholesky decomposition for numerical stability.
    Solves (X^T X + alpha I) W^T = X^T Y
    Args:
        X: Input data matrix of shape (n_samples, n_features)
        Y: Target matrix of shape (n_samples, n_targets)
        alpha: Regularization parameter (default: 0, no regularization)
    Returns:
        W_T: Transposed weight matrix of shape (n_targets, n_features)
    """
    n, d = X.shape
    XTY = X.T @ Y
    A = X.T @ X + alpha * jnp.eye(d, dtype=X.dtype)
    L = jnp.linalg.cholesky(A)
    Z = jsp.linalg.solve_triangular(L, XTY, lower=True)
    W_T = jsp.linalg.solve_triangular(L.T, Z, lower=False)
    return W_T.T
