import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_series_comparison(ax, pred, teacher, idx, title, xaxis):
    ax.plot(xaxis, pred[:, idx], linestyle="dashed")
    ax.plot(xaxis, teacher[:, idx])
    ax.set_title(title)
    ax.grid(True)


def plot_series(ax, series, idx, title, xaxis, color="blue"):
    ax.plot(xaxis, series[:, idx], label=title, color=color)
    ax.set_title(title)
    ax.grid(True)
    ax.legend()


def plot_timeseries_comparison(predictions, teacher_original, xaxis):
    teacher = teacher_original[:, :]
    alpha = 0.8
    fig = plt.figure(figsize=(12 * alpha, 8 * alpha), constrained_layout=True)

    gs = fig.add_gridspec(nrows=3, ncols=2, width_ratios=[1.2, 1.0])
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax3d.plot(
        predictions[:, 0],
        predictions[:, 1],
        predictions[:, 2],
        label="prediction",
        linestyle="dashed",
    )
    ax3d.plot(teacher[:, 0], teacher[:, 1], teacher[:, 2], label="target")
    ax3d.set_xlabel("x")
    ax3d.set_ylabel("y")
    ax3d.set_zlabel("z")
    ax3d.set_title("Trajectory")
    ax3d.legend()

    ax_x = fig.add_subplot(gs[0, 1])
    plot_series_comparison(ax_x, predictions, teacher, 0, "x", xaxis)
    ax_y = fig.add_subplot(gs[1, 1], sharex=ax_x)
    plot_series_comparison(ax_y, predictions, teacher, 1, "y", xaxis)
    ax_z = fig.add_subplot(gs[2, 1], sharex=ax_x)
    plot_series_comparison(ax_z, predictions, teacher, 2, "z", xaxis)
    ax_z.set_xlabel(r"time step $t$")
    plt.show()


def plot_timeseries(
    timeseries: np.ndarray,
    xaxis: np.ndarray,
    title: str = None,
    label: str = "QRC",
    color: str = "blue",
):
    """Plots a 3D trajectory and its x, y, z components over time."""
    alpha = 0.8
    fig = plt.figure(figsize=(12 * alpha, 8 * alpha), constrained_layout=True)
    gs = fig.add_gridspec(nrows=3, ncols=2, width_ratios=[1.2, 1.0])

    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax3d.plot(
        timeseries[:, 0],
        timeseries[:, 1],
        timeseries[:, 2],
        label=label,
        color=color,
    )
    ax3d.set_xlabel("x")
    ax3d.set_ylabel("y")
    ax3d.set_zlabel("z")
    ax3d.set_title(title if title else "Trajectory")
    ax3d.legend()
    # Plot the components of the timeseries in separate subplots
    ax_x = fig.add_subplot(gs[0, 1])
    plot_series(ax_x, timeseries, 0, "x", xaxis, color=color)
    ax_y = fig.add_subplot(gs[1, 1], sharex=ax_x)
    plot_series(ax_y, timeseries, 1, "y", xaxis, color=color)
    ax_z = fig.add_subplot(gs[2, 1], sharex=ax_x)
    plot_series(ax_z, timeseries, 2, "z", xaxis, color=color)
    ax_z.set_xlabel(r"time step $t$")
    plt.show()


def plot_ephonogram_channels(
    time: np.ndarray,
    signal: np.ndarray,
    header: dict,
    title: str = None,
):
    """Plots all ePhonogram channels against time."""
    n_channels = signal.shape[1]
    fig, axes = plt.subplots(
        n_channels,
        1,
        figsize=(10, 3 * n_channels),
        sharex=True,
        constrained_layout=True,
    )

    if n_channels == 1:
        axes = [axes]

    for axis, channel, channel_signal in zip(
        axes,
        header["channels"],
        signal.T,
    ):
        axis.plot(time, channel_signal, label=channel["name"])
        axis.set_ylabel(channel["units"])
        axis.set_title(channel["name"])
        axis.grid(True)
        axis.legend()

    axes[-1].set_xlabel("time [s]")
    if title is not None:
        fig.suptitle(title)
    plt.show()


def plot_ephonogram_overlay(
    time: np.ndarray,
    signal: np.ndarray,
    header: dict,
    title: str = None,
):
    """Plots normalized ePhonogram channels on a shared axis for quick comparison."""
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)

    for channel, channel_signal in zip(header["channels"], signal.T):
        centered = channel_signal - np.mean(channel_signal)
        scale = float(np.max(np.abs(centered)))
        normalized = centered if scale == 0 else centered / scale
        ax.plot(time, normalized, label=channel["name"])

    ax.set_xlabel("time [s]")
    ax.set_ylabel("normalized amplitude")
    ax.set_title(title if title is not None else "ePhonogram channels")
    ax.grid(True)
    ax.legend()
    plt.show()


def plot_confusion_matrix(
    y_true,
    y_pred,
    class_labels=None,
    normalize=False,
    ax=None,
    cmap="Blues",
    title=None,
):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    labels = (
        np.asarray(class_labels)
        if class_labels is not None
        else np.unique(np.concatenate((y_true, y_pred)))
    )
    label_to_index = {label: idx for idx, label in enumerate(labels)}

    matrix = np.zeros((labels.size, labels.size), dtype=np.float64)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[label_to_index[true_label], label_to_index[pred_label]] += 1

    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(matrix),
            where=row_sums != 0,
        )

    created_figure = ax is None
    if created_figure:
        fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    else:
        fig = ax.figure

    image = ax.imshow(matrix, interpolation="nearest", cmap=cmap)
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(labels.size),
        yticks=np.arange(labels.size),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title=title
        if title is not None
        else "Normalized confusion matrix"
        if normalize
        else "Confusion matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = matrix.max() / 2.0 if matrix.size and matrix.max() > 0 else 0.0
    value_format = ".2f" if normalize else ".0f"
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            ax.text(
                col_idx,
                row_idx,
                format(matrix[row_idx, col_idx], value_format),
                ha="center",
                va="center",
                color="white" if matrix[row_idx, col_idx] > threshold else "black",
            )

    return fig, ax, matrix


SEISMIC_SCALE = [
    [0.0, "#00004d"],
    [0.15, "#0000bf"],
    [0.35, "#4d4dff"],
    [0.5, "#f7f7f7"],
    [0.65, "#ff4d4d"],
    [0.85, "#bf0000"],
    [1.0, "#4d0000"],
]


def plot_baseline_vs_test(comparison_df, title="Baseline vs QRC Test Results"):
    plot_df = comparison_df.melt(
        id_vars=["model", "metric", "delta"],
        value_vars=["Baseline", "QRC Test"],
        var_name="result_type",
        value_name="value",
    )

    metric_order = ["Accuracy", "Precision", "Recall", "F1 Score"]
    models = plot_df["model"].unique().tolist()
    results = ["Baseline", "QRC Test"]
    result_colors = {"Baseline": SEISMIC_SCALE[0][1], "QRC Test": SEISMIC_SCALE[5][1]}

    x = np.arange(len(metric_order))
    n_series = max(len(models) * len(results), 1)
    bar_width = 0.8 / n_series

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    series_idx = 0
    for model in models:
        for result_type in results:
            subset = plot_df[
                (plot_df["model"] == model) & (plot_df["result_type"] == result_type)
            ].copy()
            subset = subset.set_index("metric").reindex(metric_order).reset_index()
            offset = (series_idx - (n_series - 1) / 2) * bar_width
            bars = ax.bar(
                x + offset,
                subset["value"],
                width=bar_width,
                color=result_colors[result_type],
                edgecolor="black",
                linewidth=0.8,
                label=f"{model} ({result_type})",
            )
            ax.bar_label(
                bars,
                labels=[f"{v:.3f}" for v in subset["value"]],
                padding=3,
                fontsize=9,
            )
            series_idx += 1

    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_order, rotation=20)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(title="", fontsize=10)
    plt.show()


def plot_test_minus_baseline(comparison_df, title="QRC Test - Baseline"):
    metric_order = ["Accuracy", "Precision", "Recall", "F1 Score"]
    models = comparison_df["model"].unique().tolist()
    model_palette = sns.color_palette("tab10", n_colors=max(len(models), 1))
    model_colors = {model: model_palette[i] for i, model in enumerate(models)}

    delta_pivot = (
        comparison_df.set_index(["model", "metric"])["delta"]
        .unstack("metric")
        .reindex(columns=metric_order)
    )

    x = np.arange(len(metric_order))
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    series_idx = 0
    for model in models:
        values = delta_pivot.loc[model].values
        offset = (series_idx - (len(models) - 1) / 2) * 0.35 if len(models) > 1 else 0
        bars = ax.bar(
            x + offset,
            values,
            width=0.35 if len(models) > 1 else 0.5,
            color=model_colors[model],
            edgecolor="black",
            linewidth=0.8,
            label=model,
        )
        ax.bar_label(bars, labels=[f"{v:+.3f}" for v in values], padding=3, fontsize=9)
        series_idx += 1

    ax.axhline(0, color="black", linewidth=1)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_order, rotation=20)
    ax.set_ylabel("Delta")
    if len(models) > 1:
        ax.legend(title="", fontsize=10)
    plt.show()
