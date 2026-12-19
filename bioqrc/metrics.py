from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import scipy as sp
from sklearn.linear_model import LinearRegression

jax.config.update("jax_enable_x64", True)


@jax.jit
def rmse(times: jnp.array, func_values: jnp.array):
    """
    Computes the root mean squared error.
    """
    T = len(times)
    return jnp.sqrt(jnp.sum(func_values**2) / T)


@jax.jit
def td_error(times: jnp.array, func_values: jnp.array, true_values: jnp.array):
    """
    Computes the relative time dependent error. The absolute time dependent error is normalized
    by the root mean squared error.

    Returns
    -
    time dependent error : float
    """

    def euclidian_norm(func_val: jnp.array, true_val: jnp.array) -> float:
        return jnp.sqrt(jnp.sum((func_val - true_val) ** 2))

    errors = jax.vmap(euclidian_norm)(func_val=func_values, true_val=true_values)

    rms_error = rmse(times=times, func_values=true_values)
    return errors / rms_error


@partial(jax.jit, static_argnames=("width", "averaged"))
def sliding_window_sum(sequence, width: int = 5, averaged: bool = False):
    """
    Computes the window sum with specified width.
    """
    init_sum = jnp.sum(sequence[:width])

    def body(carry, _):
        curr, idx = carry
        curr -= sequence[idx]
        curr += sequence[idx + width]
        return (curr, idx + 1), curr

    (ls, idx), interval_sum = jax.lax.scan(
        f=body, init=(init_sum, 0), xs=None, length=int(sequence.shape[0] - width)
    )

    interval_sum = jnp.concatenate([jnp.asarray([init_sum]), interval_sum])
    interval_sum = jax.lax.cond(
        averaged, lambda x: x / width, lambda x: x, interval_sum
    )
    return interval_sum


@jax.jit
def _prepare_classification_labels(
    y_true: jax.Array, y_pred: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Standardize classification targets and predictions into label vectors."""
    y_true = jnp.asarray(y_true)
    y_pred = jnp.asarray(y_pred)

    if y_true.ndim != 1:
        raise ValueError(f"y_true must have shape (N,), got {y_true.shape}")

    if y_pred.shape[0] != y_true.shape[0]:
        raise ValueError(
            f"y_true and y_pred must have same first dimension, "
            f"got {y_true.shape[0]} and {y_pred.shape[0]}"
        )

    # Case 1: multiclass probabilities/logits of shape (N, C)
    if y_pred.ndim == 2:
        pred_labels = jnp.argmax(y_pred, axis=1)

    # Case 2: binary probabilities/logits OR direct predicted labels of shape (N,)
    elif y_pred.ndim == 1:
        if jnp.issubdtype(y_pred.dtype, jnp.floating):
            pred_labels = (y_pred >= 0.5).astype(y_true.dtype)
        else:
            pred_labels = y_pred.astype(y_true.dtype)
    else:
        raise ValueError(f"y_pred must have shape (N,) or (N, C), got {y_pred.shape}")

    return y_true, pred_labels


@jax.jit
def get_accuracy(y_true: jax.Array, y_pred: jax.Array) -> jax.Array:
    """Compute accuracy for binary or multiclass classification.
    Args:
        y_true: True integer class labels, shape (N,)
        y_pred:
            - shape (N,) for predicted class indices, or
            - shape (N,) for binary probabilities/logits, or
            - shape (N, C) for multiclass logits/probabilities
    Returns:
        Scalar JAX array with accuracy.
    """
    y_true, pred_labels = _prepare_classification_labels(y_true, y_pred)
    return jnp.mean(pred_labels == y_true)


def _safe_divide(numerator: jax.Array, denominator: jax.Array) -> jax.Array:
    numerator = jnp.asarray(numerator, dtype=jnp.float64)
    denominator = jnp.asarray(denominator, dtype=jnp.float64)
    return jnp.where(denominator > 0, numerator / denominator, 0.0)


def _get_classification_labels(
    y_true: jax.Array, pred_labels: jax.Array, y_pred: jax.Array
) -> np.ndarray:
    observed_labels = np.unique(
        np.concatenate((np.asarray(y_true), np.asarray(pred_labels)))
    )

    if y_pred.ndim == 2:
        return np.arange(y_pred.shape[1])

    if observed_labels.size <= 2 and np.isin(observed_labels, [0, 1]).all():
        return np.array([0, 1])

    return observed_labels


def _get_per_class_stats(
    y_true: jax.Array, pred_labels: jax.Array, labels: np.ndarray
) -> tuple[jax.Array, jax.Array, jax.Array]:
    tp = []
    fp = []
    fn = []

    for label in labels:
        is_true_label = y_true == label
        is_pred_label = pred_labels == label

        tp.append(jnp.sum(is_true_label & is_pred_label))
        fp.append(jnp.sum(jnp.logical_not(is_true_label) & is_pred_label))
        fn.append(jnp.sum(is_true_label & jnp.logical_not(is_pred_label)))

    return jnp.asarray(tp), jnp.asarray(fp), jnp.asarray(fn)


def _reduce_classification_metric(
    labels: np.ndarray, per_class_metric: jax.Array
) -> jax.Array:
    # For binary classification we return the score for the positive class.
    # For multiclass classification we use the macro average across classes.
    if labels.size == 2:
        return per_class_metric[-1]
    return jnp.mean(per_class_metric)


def get_precision(y_true: jax.Array, y_pred: jax.Array) -> jax.Array:
    """Compute precision for binary or multiclass classification.
    Returns the positive-class precision for binary classification and the
    macro-averaged precision for multiclass classification.
    """
    y_true, pred_labels = _prepare_classification_labels(y_true, y_pred)
    labels = _get_classification_labels(y_true, pred_labels, y_pred)
    tp, fp, _ = _get_per_class_stats(y_true, pred_labels, labels)
    per_class_precision = _safe_divide(tp, tp + fp)
    return _reduce_classification_metric(labels, per_class_precision)


def get_recall(y_true: jax.Array, y_pred: jax.Array) -> jax.Array:
    """Compute recall for binary or multiclass classification.
    Returns the positive-class recall for binary classification and the
    macro-averaged recall for multiclass classification.
    """
    y_true, pred_labels = _prepare_classification_labels(y_true, y_pred)
    labels = _get_classification_labels(y_true, pred_labels, y_pred)
    tp, _, fn = _get_per_class_stats(y_true, pred_labels, labels)
    per_class_recall = _safe_divide(tp, tp + fn)
    return _reduce_classification_metric(labels, per_class_recall)


def get_f1_score(y_true: jax.Array, y_pred: jax.Array) -> jax.Array:
    """Compute F1 score for binary or multiclass classification.
    Returns the positive-class F1 score for binary classification and the
    macro-averaged F1 score for multiclass classification.
    """
    y_true, pred_labels = _prepare_classification_labels(y_true, y_pred)
    labels = _get_classification_labels(y_true, pred_labels, y_pred)
    tp, fp, fn = _get_per_class_stats(y_true, pred_labels, labels)

    per_class_precision = _safe_divide(tp, tp + fp)
    per_class_recall = _safe_divide(tp, tp + fn)
    per_class_f1 = _safe_divide(
        2 * per_class_precision * per_class_recall,
        per_class_precision + per_class_recall,
    )

    return _reduce_classification_metric(labels, per_class_f1)


def mean_log_dist(traj, dt, t_min=0, t_max=3, time_sep=1):
    if not isinstance(traj, np.ndarray) or traj.ndim != 2:
        raise ValueError("traj should be a 2D array.")
    if not isinstance(dt, (int, float)) or dt <= 0:
        raise ValueError("dt should be a positive.")
    if not isinstance(time_sep, int) or time_sep < 0:
        raise ValueError("time separation should be a non-negative integer.")

    traj = jnp.asarray(traj)
    tau_min = int(t_min / dt)
    tau_max = int(t_max / dt)
    taus = np.arange(tau_min, tau_max, 10)

    tree = sp.spatial.cKDTree(traj)
    nearest_idx = tree.query(traj, k=[1, 1 + time_sep])[1]

    n = traj.shape[0]
    in_bounds = (nearest_idx[:, 1] + tau_max < n) & (nearest_idx[:, 0] + tau_max < n)
    nearest_idx = nearest_idx[in_bounds]

    points = nearest_idx[::, 0]
    nns = nearest_idx[::, 1]

    def step(_, tau):
        p = traj[points + tau]
        q = traj[nns + tau]
        dist = jnp.linalg.norm(p - q, axis=-1)
        valid = dist > 0
        log_dist = jnp.where(valid, jnp.log(jnp.maximum(dist, 1e-16)), 0.0)
        mean_logd = jnp.mean(log_dist)
        return None, mean_logd

    _, mean_logd = jax.lax.scan(step, None, taus)
    times = taus * dt

    return times, mean_logd


def mean_log_dist_improved(
    traj,
    dt: float,
    neighbours: int = 3,
    t_min: float = 0,
    t_max: float = 3,
    time_sep: int = 1,
    tau_step: int = 10,
    eps: float = 1e-16,
):
    """Improved version of mean_log_dist that finds multiple nearest neighbors and averages their
    distances to reduce noise in the estimation of the Lyapunov exponent.
    Args:
        traj: 2D numpy array of shape (n_samples, n_features) representing the trajectory in state space.
        dt: Time step of the trajectory.
        neighbours: Number of nearest neighbors to consider for averaging.
        t_min: Minimum time to consider for the Lyapunov exponent estimation (in time units).
        t_max: Maximum time to consider for the Lyapunov exponent estimation (in time units).
        time_sep: Theiler window size (in number of samples) to exclude temporally close neighbors.
        tau_step: Step size (in number of samples) for the time lags to consider.
        eps: Small constant to avoid log(0) issues.
    Returns:
        times: 1D array of time lags corresponding to the mean log distances.
        mean_logd: 1D array of mean log distances to nearest neighbors at each time lag.
    """
    if not isinstance(traj, np.ndarray) or traj.ndim != 2:
        raise ValueError("traj should be a 2D numpy array.")
    if not isinstance(dt, (int, float)) or dt <= 0:
        raise ValueError("dt should be positive.")
    if not isinstance(time_sep, int) or time_sep < 0:
        raise ValueError("time_sep should be a non-negative integer.")
    if not isinstance(neighbours, int) or neighbours < 1:
        raise ValueError("neighbours should be a positive integer.")
    if not isinstance(tau_step, int) or tau_step < 1:
        raise ValueError("tau_step should be a positive integer.")

    traj_np = np.asarray(traj)
    traj_j = jnp.asarray(traj_np)

    tau_min = int(t_min / dt)
    tau_max = int(t_max / dt)
    if tau_max <= tau_min:
        raise ValueError("t_max must be > t_min (after conversion to samples).")

    taus = jnp.asarray(np.arange(tau_min, tau_max, tau_step), dtype=jnp.int32)
    n = traj_np.shape[0]
    tree = sp.spatial.cKDTree(traj_np)
    # We query more neighbors than needed to account for the Theiler window and ensure we have enough
    # valid neighbors.
    k_search = min(n, max(neighbours + 2 * time_sep + 50, neighbours + 10))
    # Query the k nearest neighbors for each point in the trajectory
    _, idx = tree.query(traj_np, k=k_search)
    nn_idx = np.full((n, neighbours), -1, dtype=np.int32)

    for i in range(n):
        candidates = idx[i]
        # symmetric (theiler) window
        valid = candidates[np.abs(candidates - i) > time_sep]
        if valid.size >= neighbours:
            nn_idx[i] = valid[:neighbours]

    valid_idx = (nn_idx != -1).all(axis=1)
    points_np = np.arange(n, dtype=np.int32)[valid_idx]
    nn_idx = nn_idx[valid_idx]

    valid_points = points_np + tau_max < n
    valid_neigh = (nn_idx + tau_max < n).all(axis=1)
    valids = valid_points & valid_neigh

    points = jnp.asarray(points_np[valids], dtype=jnp.int32)[:, None]
    nns = jnp.asarray(nn_idx[valids], dtype=jnp.int32)

    if points.shape[0] == 0:
        raise ValueError(
            "No valid point-neighbor pairs after applying Theiler window and tau_max constraints. "
            "Try reducing time_sep, t_max, or increasing data length."
        )

    def step(_, tau):
        p = traj_j[points + tau]
        q = traj_j[nns + tau]
        dist = jnp.linalg.norm(p - q, axis=2)
        dist_mean = jnp.mean(dist, axis=1)

        log_dist = jnp.log(jnp.maximum(dist_mean, eps))
        mean_logd = jnp.mean(log_dist)
        return None, mean_logd

    _, mean_logd = jax.lax.scan(step, None, taus)
    times = taus.astype(jnp.float32) * dt
    return times, mean_logd


def lyapunov_exp(
    traj: np.array,
    dt: int,
    neighbours: int = 3,
    t_min: float = 0.8,
    t_max: float = 3,
    time_sep: int = 1,
    tau_step: int = 10,
    eps: float = 1e-16,
    plot=False,
):
    # times, mean_logd = mean_log_dist(
    #     traj=traj, dt=dt, t_min=t_min, t_max=t_max, time_sep=time_sep
    # )
    times, mean_logd = mean_log_dist_improved(
        traj=traj,
        dt=dt,
        neighbours=neighbours,
        t_min=t_min,
        t_max=t_max,
        time_sep=time_sep,
        tau_step=tau_step,
        eps=eps,
    )
    if len(mean_logd) < 2:
        raise ValueError("Insufficient data to compute the Lyapunov exponent.")

    slope = (mean_logd[-1] - mean_logd[0]) / (times[-1] - times[0])
    times = times.reshape(-1, 1)
    mean_logd = mean_logd.reshape(-1, 1)

    model = LinearRegression()
    model.fit(times, mean_logd)

    lyap_exp = model.coef_[0]
    intercept = model.intercept_
    r_squared = model.score(times, mean_logd)

    if plot:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 6))
        plt.title(f"Lyapunov Exponent Estimation: {lyap_exp[0]:.4f}")
        plt.plot(times, mean_logd, "o-", label="Log Distances")
        plt.plot(
            times,
            lyap_exp * times + intercept,
            "r--",
            label="Regression Line",
        )
        plt.xlabel("Time ($dt \\cdot tau$)")
        plt.ylabel("Logarithmic Distance to Nearest Neighbors")
        plt.legend()
        plt.grid(True)
        plt.show()
    return lyap_exp[0], slope, intercept[0], r_squared


def forecast_horizon(max_step: int, dt: int, lyapunov_exp: int):
    """Computes the forecast horizon based on the maximum step before error exceeds threshold, time step, and Lyapunov exponent.
    Args:
        max_step: The maximum number of steps before the error exceeds the threshold.
        dt: The time step of the trajectory.
        lyapunov_exp: The Lyapunov exponent of the system.
    Returns:
        The forecast horizon in time units.
    """
    if lyapunov_exp <= 0:
        return np.inf
    return max_step * dt * lyapunov_exp


def _window_samples(fs: float, window_ms: float) -> int:
    """Convert a window length in ms to an odd number of samples."""
    if fs <= 0:
        raise ValueError("fs must be positive.")
    samples = max(1, int(round(fs * window_ms / 1000.0)))
    if samples % 2 == 0:
        samples += 1
    return samples


def preprocess_ecg_median(
    ecg: np.ndarray,
    fs: float,
    short_window_ms: float = 200.0,
    long_window_ms: float = 600.0,
    normalize: str = "minmax",
):
    """Preprocess a 1D ECG trace using the double-median baseline correction used in
    Wang et al. (2021, Entropy 23(1):119, doi:10.3390/e23010119).

    The paper removes baseline wander by estimating the baseline with two median
    filters of 200 ms and 600 ms and subtracting it from the raw ECG. This
    implementation keeps the same time-domain windows and adapts the kernel sizes
    to the input sampling frequency.

    Args:
        ecg: 1D ECG signal.
        fs: Sampling frequency in Hz.
        short_window_ms: Width of the first median filter.
        long_window_ms: Width of the second median filter.
        normalize: Optional post-processing normalization. Supported values are
            "minmax", "zscore", or None.
    Returns:
        cleaned: Baseline-corrected ECG signal.
        baseline: Estimated baseline wander.
    """
    ecg = np.asarray(ecg, dtype=float)
    if ecg.ndim != 1:
        raise ValueError("ecg must be a 1D array.")

    short_kernel = _window_samples(fs, short_window_ms)
    long_kernel = _window_samples(fs, long_window_ms)

    baseline = sp.signal.medfilt(ecg, kernel_size=short_kernel)
    baseline = sp.signal.medfilt(baseline, kernel_size=long_kernel)
    cleaned = ecg - baseline

    if normalize is None:
        return cleaned, baseline
    if normalize == "minmax":
        low = float(np.min(cleaned))
        high = float(np.max(cleaned))
        if high > low:
            cleaned = (cleaned - low) / (high - low)
        else:
            cleaned = np.zeros_like(cleaned)
        return cleaned, baseline
    if normalize == "zscore":
        std = np.std(cleaned)
        if std > 0:
            cleaned = (cleaned - np.mean(cleaned)) / std
        else:
            cleaned = cleaned - np.mean(cleaned)
        return cleaned, baseline

    raise ValueError("normalize must be one of {'minmax', 'zscore', None}.")
