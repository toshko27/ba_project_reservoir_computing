import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

FIGURE_FACE = "#FCF9F9"
# AX_FACE = "#F8F8F5"
AX_FACE = "#FFFFFF"
GRID_COLOR = "#9AA3AE"
SPINE_COLOR = "#505050"
LEGEND_EDGE = "#D8D8D8"
ALTERNATING_BAND = "#EEF1F5"

DATASET_COLORS = {
    "ECG200": "#0072B2",
    "Bonn": "#E69F00",
    "MIT-BIH": "#009E73",
    "INCART": "#CC79A7",
    "MIT-SUB": "#8C6BB1",
    "MIT frag 0.5": "#E69F00",
    "MIT frag 0.33": "#56B4E9",
    "MIT frag 0.25": "#CC79A7",
    "MIT frag 0.2": "#0072B2",
    "MIT frag 0.125": "#D55E00",
    "MIT left": "#009E73",
    "MIT frag left 0.5": "#55B89A",
    "MIT frag left 0.25": "#A7DCCF",
    "MIT right": "#0072B2",
    "MIT frag right 0.5": "#56B4E9",
    "MIT frag right 0.25": "#B8DDF4",
    "MIT 50:50": "#0072B2",
    "MIT 40:60": "#56B4E9",
    "MIT 30:70": "#B8DDF4",
}

READOUT_COLORS = {
    "Ridge Classifier": "#0072B2",
    "Random Forest": "#56B4E9",
    "SVM": "#CC79A7",
}

DIFFERENCE_COLORS = {
    "classical_minus_baseline": "#4C78A8",
    "quantum_minus_baseline": "#F58518",
    "quantum_minus_classical": "#54A24B",
    "classical_minus_classifier_only": "#4C78A8",
    "quantum_minus_classifier_only": "#F58518",
}

READOUT_ORDER = ["Ridge Classifier", "Random Forest", "SVM"]
DATASET_ORDER = ["Bonn", "ECG200", "INCART", "MIT-BIH", "MIT-SUB"]
DATASET_DISPLAY_NAMES = {
    "MIT": "MIT-BIH",
    "MIT Sub (Normal)": "MIT-SUB",
}
BEST_MODEL_COLORS = {
    "Best Classical": "#3E6EA1",
    "Best Quantum": "#F28E2B",
    "Best Classifier-Only": "#4E9F63",
}
FRAGMENTATION_SUFFIX_TO_VALUE = {
    "05": 0.50,
    "033": 0.33,
    "025": 0.25,
    "02": 0.20,
    "0125": 0.125,
}
FULL_DATA_FRACTION = 1.00
FRAGMENTATION_TICKS = [FULL_DATA_FRACTION, 0.50, 0.33, 0.25, 0.20, 0.125]
FRAGMENTATION_TICK_LABELS = ["100%", "50%", "33%", "25%", "20%", "12.5%"]
MIT_FRAGMENTATION_FAMILIES = {
    "Best Classifier-Only": "final_layer_mit_top_configs_testing_results",
    "Best Classical": "classical_reservoir_mit_top_configs_testing_results",
    "Best Quantum": "quantum_reservoir_mit_top_configs_testing_results",
}
FRACTION_LABEL_MAP = dict(zip(FRAGMENTATION_TICKS, FRAGMENTATION_TICK_LABELS))


def norm_readout(value):
    value = str(value).lower()
    if "svm" in value:
        return "SVM"
    if "linear" in value:
        return "Ridge Classifier"
    if "rf" in value or "forest" in value:
        return "Random Forest"
    return None


def short_readout_label(value):
    normalized = norm_readout(value)
    if normalized == "Random Forest":
        return "RF"
    return normalized or str(value)


def display_dataset_label(value):
    label = str(value)
    return DATASET_DISPLAY_NAMES.get(label, label)


def ordered_dataset_labels(values):
    labels = []
    for value in values:
        if pd.isna(value):
            continue
        label = display_dataset_label(value)
        if label not in labels:
            labels.append(label)

    preferred = [label for label in DATASET_ORDER if label in labels]
    extras = [label for label in labels if label not in DATASET_ORDER]
    return preferred + extras


def apply_dataset_order(df, column="dataset", sort_columns=None):
    if df.empty or column not in df.columns:
        return df, []

    dataset_labels = ordered_dataset_labels(df[column].tolist())
    ordered = df.assign(
        **{
            column: pd.Categorical(
                df[column],
                categories=dataset_labels,
                ordered=True,
            )
        }
    )

    if sort_columns is None:
        sort_columns = [column]

    ordered = ordered.sort_values(sort_columns).reset_index(drop=True)
    ordered[column] = ordered[column].astype(str)
    return ordered, dataset_labels


def format_reservoir_architecture_label(model_order, model_label):
    if model_order < 0:
        return model_label
    if model_order < 1000:
        nodes = int(model_order)
        return f"CR ({nodes} N)"
    if model_order < 2000:
        n_qubits = int(model_order - 1000)
        return f"QR ({n_qubits} Q)"
    return model_label


def architecture_group_name(model_order):
    if model_order < 0:
        return "Classifier-Only"
    if model_order < 1000:
        return "CR"
    if model_order < 2000:
        return "QR"
    return "Classifier-Only"


def apply_architecture_group_styling(ax, model_order, display_labels):
    group_colors = {
        # "CR": "#E4E4E4",
        # "QR": "#DCE9FF",
        "CR": "#FFFFFF",
        "QR": "#FFFFFF",
    }

    groups = [
        architecture_group_name(row.model_order)
        for row in model_order.itertuples(index=False)
    ]
    spans = []
    start = 0
    for idx in range(1, len(groups) + 1):
        if idx == len(groups) or groups[idx] != groups[start]:
            spans.append((groups[start], start, idx - 1))
            start = idx

    for group_name, start_idx, end_idx in spans:
        if group_name in group_colors:
            span_start = -0.5 if start_idx == 0 else start_idx - 0.5
            ax.axvspan(
                span_start,
                end_idx + 0.5,
                color=group_colors[group_name],
                alpha=1,
                zorder=0,
            )

    for _, _, end_idx in spans[:-1]:
        ax.axvline(end_idx + 0.5, color="#8C8C8C", linewidth=1.2, alpha=0.9, zorder=1)

    tick_texts = ax.set_xticklabels(display_labels)
    for text, group_name in zip(tick_texts, groups):
        if group_name == "Classifier-Only":
            text.set_fontweight("bold")

    return tick_texts


def apply_common_figure_style(
    fig,
    ax,
    *,
    title,
    xlabel,
    ylabel,
    ylim=None,
    xlim=None,
    title_size=15,
):
    fig.patch.set_facecolor(FIGURE_FACE)
    ax.set_facecolor(AX_FACE)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_title("")
    fig.suptitle(title, fontsize=title_size, y=0.99)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.grid(axis="y", alpha=0.2, color=GRID_COLOR, linewidth=0.9, zorder=1)


def apply_common_legend_style(fig, ax, *, ncols, y_anchor=0.949):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=True,
        fancybox=True,
        framealpha=0.95,
        edgecolor=LEGEND_EDGE,
        ncols=ncols,
        loc="upper center",
        bbox_to_anchor=(0.5, y_anchor),
    )


def finalize_figure(fig, *, top=0.95):
    fig.tight_layout(rect=(0, 0, 1, top))


def apply_alternating_category_bands(ax, centers, *, half_width=0.5):
    for idx, center in enumerate(centers):
        if idx % 2 == 0:
            ax.axvspan(
                center - half_width,
                center + half_width,
                color=ALTERNATING_BAND,
                alpha=0.65,
                zorder=0,
            )


def apply_bar_style(bars):
    for bar in bars:
        bar.set_path_effects(
            [
                pe.SimplePatchShadow(offset=(1.2, -1.2), alpha=0.16),
                pe.Normal(),
            ]
        )


def resolve_results_path(path_str):
    raw_path = Path(path_str)
    cwd_name = Path.cwd().name
    candidates = [raw_path]

    if not raw_path.parts or raw_path.parts[0] != "classification":
        candidates.append(Path("classification") / raw_path)
    elif len(raw_path.parts) > 1:
        stripped = Path(*raw_path.parts[1:])
        if cwd_name == "classification":
            candidates = [stripped, raw_path]
        else:
            candidates.append(stripped)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return candidates[0]


def resolve_dataset_spec_paths(spec):
    weighted_paths = {
        kind: resolve_results_path(spec[kind])
        for kind in ("classical", "quantum", "readout")
    }
    if all(path.exists() for path in weighted_paths.values()):
        return weighted_paths, "weighted"

    fallback_spec = {
        kind: spec[kind].replace("_weighted", "")
        for kind in ("classical", "quantum", "readout")
    }
    fallback_paths = {
        kind: resolve_results_path(fallback_spec[kind])
        for kind in ("classical", "quantum", "readout")
    }
    if all(path.exists() for path in fallback_paths.values()):
        return fallback_paths, "unweighted"

    missing = {
        kind: str(path)
        for kind, path in {**weighted_paths, **fallback_paths}.items()
        if not path.exists()
    }
    missing_text = ", ".join(
        f"{kind}: {path}" for kind, path in sorted(missing.items())
    )
    raise FileNotFoundError(
        f"Could not resolve result files for {spec['label']}: {missing_text}"
    )


def build_best_family_rows(
    classical_df,
    quantum_df,
    readout_df,
    *,
    metric,
    fragmentation,
    source_files,
):
    rows = []
    source_map = {
        "Best Classical": ("classical", classical_df),
        "Best Quantum": ("quantum", quantum_df),
        "Best Classifier-Only": ("baseline", readout_df),
    }

    for model_family, (source_type, df) in source_map.items():
        if metric not in df.columns:
            continue
        df = df.dropna(subset=[metric]).copy()
        if df.empty:
            continue

        best_row = df.sort_values(metric, ascending=False).iloc[0]
        readout_label = short_readout_label(best_row.get("readout"))
        architecture_label = "Classifier-Only"
        config_label = readout_label

        if source_type == "classical":
            nodes = int(best_row["nodes"])
            architecture_label = f"CR ({nodes} N)"
            config_label = f"{readout_label} | {nodes} N"
        elif source_type == "quantum":
            n_qubits = int(best_row["n_qubits"])
            architecture_label = f"QR ({n_qubits} Q)"
            config_label = f"{readout_label} | {n_qubits} Q"

        rows.append(
            {
                "model_family": model_family,
                "fragmentation": fragmentation,
                "score": float(best_row[metric]),
                "readout": norm_readout(best_row.get("readout")),
                "architecture_label": architecture_label,
                "config_label": config_label,
                "source_file": source_files[model_family],
            }
        )

    return rows


def infer_fragmentation_from_spec(spec):
    classical_path = str(spec["classical"])
    match = re.search(r"fragmentation_(\d+)\.csv$", classical_path)
    if match:
        value = FRAGMENTATION_SUFFIX_TO_VALUE.get(match.group(1))
        if value is not None:
            return value
    return FULL_DATA_FRACTION


def prepare_dataset_records(spec, metric="test_f1"):
    paths, source_variant = resolve_dataset_spec_paths(spec)
    dataset_label = display_dataset_label(spec["label"])
    group_label = display_dataset_label(spec.get("group", spec["label"]))

    classical = pd.read_csv(paths["classical"]).copy()
    quantum = pd.read_csv(paths["quantum"]).copy()
    readout = pd.read_csv(paths["readout"]).copy()

    records = []

    if "nodes" in classical.columns:
        subset = classical[classical["nodes"].notna()].copy()
        subset["readout_norm"] = subset["readout"].apply(norm_readout)
        grouped = (
            subset.dropna(subset=["readout_norm"])
            .groupby(["readout_norm", "nodes"], as_index=False)[metric]
            .max()
        )
        for row in grouped.itertuples(index=False):
            records.append(
                {
                    "dataset": dataset_label,
                    "group": group_label,
                    "source_variant": source_variant,
                    "source_type": "classical",
                    "readout": row.readout_norm,
                    "model_order": int(row.nodes),
                    "model_label": f"{int(row.nodes)} nodes",
                    "score": float(getattr(row, metric)),
                }
            )

    if "n_qubits" in quantum.columns:
        subset = quantum[quantum["n_qubits"].notna()].copy()
        subset["readout_norm"] = subset["readout"].apply(norm_readout)
        grouped = (
            subset.dropna(subset=["readout_norm"])
            .groupby(["readout_norm", "n_qubits"], as_index=False)[metric]
            .max()
        )
        for row in grouped.itertuples(index=False):
            n_qubits = int(row.n_qubits)
            records.append(
                {
                    "dataset": dataset_label,
                    "group": group_label,
                    "source_variant": source_variant,
                    "source_type": "quantum",
                    "readout": row.readout_norm,
                    "model_order": 1000 + n_qubits,
                    "model_label": f"{n_qubits} qubits",
                    "score": float(getattr(row, metric)),
                }
            )

    readout = readout.copy()
    readout["readout_norm"] = readout["readout"].apply(norm_readout)
    grouped = (
        readout.dropna(subset=["readout_norm"])
        .groupby("readout_norm", as_index=False)[metric]
        .max()
    )
    for row in grouped.itertuples(index=False):
        records.append(
            {
                "dataset": dataset_label,
                "group": group_label,
                "source_variant": source_variant,
                "source_type": "baseline",
                "readout": row.readout_norm,
                "model_order": -1,
                "model_label": "Classifier-Only",
                "score": float(getattr(row, metric)),
            }
        )

    return pd.DataFrame.from_records(records)


def build_results_frame(dataset_specs, metric="test_f1"):
    frames = [prepare_dataset_records(spec, metric=metric) for spec in dataset_specs]
    results = pd.concat(frames, ignore_index=True)
    ordered, _ = apply_dataset_order(
        results,
        sort_columns=["readout", "model_order", "dataset"],
    )
    return ordered


def extract_best_model_summary(dataset_specs, metric="test_f1"):
    score_columns = {
        "accuracy_score": "test_accuracy",
        "recall_score": "test_recall",
        "precision_score": "test_precision",
        "f1_score": "test_f1",
    }
    rows = []
    for spec in dataset_specs:
        paths, source_variant = resolve_dataset_spec_paths(spec)
        dataset_label = display_dataset_label(spec["label"])
        group_label = display_dataset_label(spec.get("group", spec["label"]))
        source_map = {
            "Best Classical": ("classical", pd.read_csv(paths["classical"]).copy()),
            "Best Quantum": ("quantum", pd.read_csv(paths["quantum"]).copy()),
            "Best Classifier-Only": (
                "baseline",
                pd.read_csv(paths["readout"]).copy(),
            ),
        }

        for model_family, (source_type, df) in source_map.items():
            df = df.dropna(subset=[metric]).copy()
            best_row = df.sort_values(metric, ascending=False).iloc[0]
            readout_label = norm_readout(best_row.get("readout"))
            architecture_label = "Classifier-Only"
            config_label = short_readout_label(best_row.get("readout"))

            if source_type == "classical":
                nodes = int(best_row["nodes"])
                architecture_label = f"CR ({nodes} N)"
                config_label = (
                    f"{short_readout_label(best_row.get('readout'))}\n{nodes} N"
                )
            elif source_type == "quantum":
                n_qubits = int(best_row["n_qubits"])
                architecture_label = f"QR ({n_qubits} Q)"
                config_label = (
                    f"{short_readout_label(best_row.get('readout'))}\n{n_qubits} Q"
                )

            row = {
                "dataset": dataset_label,
                "group": group_label,
                "source_variant": source_variant,
                "model_family": model_family,
                "source_type": source_type,
                "best_readout": readout_label,
                "architecture_label": architecture_label,
                "config_label": config_label,
                "score": float(best_row[metric]),
            }
            for output_column, source_column in score_columns.items():
                row[output_column] = (
                    float(best_row[source_column])
                    if source_column in best_row and pd.notna(best_row[source_column])
                    else np.nan
                )
            rows.append(row)

    summary = pd.DataFrame(rows)
    ordered, _ = apply_dataset_order(
        summary,
        sort_columns=["dataset", "model_family"],
    )
    return ordered


def summarize_mit_fragmentation_best(
    metric="test_f1",
    weighted=True,
    studies_dir="classification/heartbeats_mit_half/studies",
):
    studies_path = resolve_results_path(studies_dir)
    rows = []

    for model_family, stem in MIT_FRAGMENTATION_FAMILIES.items():
        weighted_token = "_weighted" if weighted else ""
        full_results_path = studies_path / f"{stem}{weighted_token}.csv"
        pattern = f"{stem}{weighted_token}_fragmentation_*.csv"

        if full_results_path.exists():
            df = pd.read_csv(full_results_path).dropna(subset=[metric]).copy()
            if not df.empty:
                rows.extend(
                    build_best_family_rows(
                        classical_df=df
                        if model_family == "Best Classical"
                        else pd.DataFrame(),
                        quantum_df=df
                        if model_family == "Best Quantum"
                        else pd.DataFrame(),
                        readout_df=df
                        if model_family == "Best Classifier-Only"
                        else pd.DataFrame(),
                        metric=metric,
                        fragmentation=FULL_DATA_FRACTION,
                        source_files={model_family: full_results_path.name},
                    )
                )

        for csv_path in sorted(studies_path.glob(pattern)):
            match = re.search(r"fragmentation_(\d+)\.csv$", csv_path.name)
            if not match:
                continue

            fragmentation = FRAGMENTATION_SUFFIX_TO_VALUE.get(match.group(1))
            if fragmentation is None:
                continue

            df = pd.read_csv(csv_path).dropna(subset=[metric]).copy()
            if df.empty:
                continue

            rows.extend(
                build_best_family_rows(
                    classical_df=df
                    if model_family == "Best Classical"
                    else pd.DataFrame(),
                    quantum_df=df if model_family == "Best Quantum" else pd.DataFrame(),
                    readout_df=df
                    if model_family == "Best Classifier-Only"
                    else pd.DataFrame(),
                    metric=metric,
                    fragmentation=fragmentation,
                    source_files={model_family: csv_path.name},
                )
            )

    if not rows:
        raise FileNotFoundError(
            f"No MIT fragmentation result files found in {studies_path}"
        )

    summary = pd.DataFrame(rows).sort_values(
        ["model_family", "fragmentation"], ascending=[True, False]
    )
    return summary.reset_index(drop=True)


def summarize_fragmentation_best_from_specs(dataset_specs, metric="test_f1"):
    rows = []

    for spec in dataset_specs:
        paths, _ = resolve_dataset_spec_paths(spec)
        fragmentation = infer_fragmentation_from_spec(spec)

        classical_df = pd.read_csv(paths["classical"]).copy()
        quantum_df = pd.read_csv(paths["quantum"]).copy()
        readout_df = pd.read_csv(paths["readout"]).copy()

        rows.extend(
            build_best_family_rows(
                classical_df=classical_df,
                quantum_df=quantum_df,
                readout_df=readout_df,
                metric=metric,
                fragmentation=fragmentation,
                source_files={
                    "Best Classical": paths["classical"].name,
                    "Best Quantum": paths["quantum"].name,
                    "Best Classifier-Only": paths["readout"].name,
                },
            )
        )

    if not rows:
        raise ValueError("No fragmentation specs produced summary rows.")

    summary = pd.DataFrame(rows).sort_values(
        ["model_family", "fragmentation"], ascending=[True, False]
    )
    return summary.reset_index(drop=True)


def plot_fragmentation_summary_panel(
    ax,
    summary,
    *,
    title,
    show_ylabel,
    show_legend_labels,
    ylim,
):
    fractions = [
        fraction
        for fraction in FRAGMENTATION_TICKS
        if fraction in set(summary["fragmentation"].tolist())
    ]
    tick_positions = np.arange(len(fractions), dtype=float)
    position_map = dict(zip(fractions, tick_positions))

    for idx, x_center in enumerate(tick_positions):
        if idx % 2 == 0:
            ax.axvspan(
                x_center - 0.28,
                x_center + 0.28,
                color=ALTERNATING_BAND,
                alpha=0.6,
                zorder=0,
            )

    marker_map = {
        "Best Classical": "o",
        "Best Quantum": "D",
        "Best Classifier-Only": "s",
    }

    for model_family in MIT_FRAGMENTATION_FAMILIES:
        subset = (
            summary[summary["model_family"] == model_family]
            .sort_values("fragmentation", ascending=False)
            .reset_index(drop=True)
        )
        if subset.empty:
            continue

        x = subset["fragmentation"].map(position_map).to_numpy(dtype=float)
        y = subset["score"].to_numpy(dtype=float)
        color = BEST_MODEL_COLORS[model_family]

        ax.plot(
            x,
            y,
            color=color,
            linewidth=2.6,
            marker=marker_map[model_family],
            markersize=8,
            markerfacecolor=color,
            markeredgecolor="#1F1F1F",
            markeredgewidth=0.9,
            label=model_family if show_legend_labels else "_nolegend_",
            zorder=3,
        )

    ax.set_xticks(tick_positions)
    ax.set_xticklabels([FRACTION_LABEL_MAP[fraction] for fraction in fractions])
    ax.set_facecolor(AX_FACE)
    ax.set_title(title, fontsize=13, pad=8, fontweight="bold")
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.45, len(fractions) - 0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.grid(axis="y", alpha=0.2, color=GRID_COLOR, linewidth=0.9, zorder=1)
    ax.set_ylabel("F1-Score" if show_ylabel else "")

    y_min, y_max = ax.get_ylim()
    span = y_max - y_min
    label_rows = {
        "Best Classical": y_min + 0.085 * span,
        "Best Quantum": y_min + 0.135 * span,
        "Best Classifier-Only": y_min + 0.185 * span,
    }

    for model_family in MIT_FRAGMENTATION_FAMILIES:
        subset = (
            summary[summary["model_family"] == model_family]
            .sort_values("fragmentation", ascending=False)
            .reset_index(drop=True)
        )
        if subset.empty:
            continue

        color = BEST_MODEL_COLORS[model_family]
        y_label = label_rows[model_family]

        for row in subset.itertuples(index=False):
            ax.annotate(
                row.config_label,
                xy=(position_map[row.fragmentation], y_label),
                xytext=(0, 0),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8.4,
                color="#1F1F1F",
                bbox={
                    "boxstyle": "round,pad=0.25,rounding_size=0.12",
                    "facecolor": "#FFFFFF",
                    "edgecolor": color,
                    "linewidth": 1.0,
                },
                zorder=5,
            )

    return fractions


def plot_mit_fragmentation_trends(
    metric="test_f1",
    weighted=True,
    studies_dir="classification/heartbeats_mit_half/studies",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="mit_fragmentation_trends",
):
    summary = summarize_mit_fragmentation_best(
        metric=metric,
        weighted=weighted,
        studies_dir=studies_dir,
    )

    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12.6, 6.8))
    plot_fragmentation_summary_panel(
        ax,
        summary,
        title="",
        show_ylabel=True,
        show_legend_labels=True,
        ylim=(0.25, 0.98) if not weighted else (0.25, 0.68),
    )
    fig.patch.set_facecolor(FIGURE_FACE)
    fig.suptitle(
        "MIT: Best Model Trends Across Fragmentation Levels", fontsize=15, y=0.97
    )
    ax.set_xlabel("Fragment Fraction")
    ax.text(
        0.99,
        -0.12,
        "smaller fragments ->",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        color="#4E4E4E",
    )
    apply_common_legend_style(fig, ax, ncols=3)
    finalize_figure(fig, top=0.9)

    weighted_suffix = "" if weighted else "_unweighted"
    output_path = outdir / f"{prefix}{weighted_suffix}.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        from IPython.display import display

        display(fig)
    plt.close(fig)

    return summary, output_path


def plot_mit_fragmentation_trends_left_right(
    mit_specs_left,
    mit_specs_right,
    metric="test_f1",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="mit_fragmentation_trends_left_right",
):
    left_summary = summarize_fragmentation_best_from_specs(
        mit_specs_left,
        metric=metric,
    )
    right_summary = summarize_fragmentation_best_from_specs(
        mit_specs_right,
        metric=metric,
    )

    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.8), sharey=True)
    ylim = (0.25, 0.68)

    plot_fragmentation_summary_panel(
        axes[0],
        left_summary,
        title="MIT Left",
        show_ylabel=True,
        show_legend_labels=True,
        ylim=ylim,
    )
    plot_fragmentation_summary_panel(
        axes[1],
        right_summary,
        title="MIT Right",
        show_ylabel=False,
        show_legend_labels=False,
        ylim=ylim,
    )

    fig.patch.set_facecolor(FIGURE_FACE)
    fig.suptitle(
        "MIT: Best Model Trends Across Fragmentation Levels", fontsize=15, y=0.97
    )
    for ax in axes:
        ax.set_xlabel("Fragment Fraction")
    axes[1].text(
        0.99,
        -0.12,
        "smaller fragments ->",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=10,
        color="#4E4E4E",
    )
    apply_common_legend_style(fig, axes[0], ncols=3)
    finalize_figure(fig, top=0.9)

    output_path = outdir / f"{prefix}.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        from IPython.display import display

        display(fig)
    plt.close(fig)

    combined = pd.concat(
        [left_summary.assign(panel="left"), right_summary.assign(panel="right")],
        ignore_index=True,
    )
    return combined, output_path


def plot_best_models_by_dataset(
    dataset_specs,
    metric="test_f1",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="best_models_by_dataset",
):
    summary = extract_best_model_summary(dataset_specs, metric=metric)
    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    summary, datasets = apply_dataset_order(
        summary,
        sort_columns=["dataset", "model_family"],
    )
    model_families = ["Best Classical", "Best Quantum", "Best Classifier-Only"]

    fig, ax = plt.subplots(figsize=(13.8, 7.4))
    x = np.arange(len(datasets))
    width = 0.24
    offsets = (np.arange(len(model_families)) - (len(model_families) - 1) / 2) * width

    apply_alternating_category_bands(ax, x)

    for i, model_family in enumerate(model_families):
        subset = (
            summary[summary["model_family"] == model_family]
            .set_index("dataset")
            .reindex(datasets)
        )
        values = subset["score"].to_numpy(dtype=float)
        bars = ax.bar(
            x + offsets[i],
            values,
            width=width,
            color=BEST_MODEL_COLORS[model_family],
            edgecolor="#1F1F1F",
            linewidth=0.9,
            label=model_family,
            zorder=3,
        )
        apply_bar_style(bars)

        for j, bar in enumerate(bars):
            config_text = subset.iloc[j]["config_label"]
            score_text = f"{bar.get_height():.3f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.018,
                score_text,
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#1F1F1F",
                zorder=5,
            )
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.085,
                config_text,
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#1F1F1F",
                bbox={
                    "boxstyle": "round,pad=0.28,rounding_size=0.15",
                    "facecolor": "#FFFFFF",
                    "edgecolor": BEST_MODEL_COLORS[model_family],
                    "linewidth": 1.0,
                },
                zorder=6,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=12)
    apply_common_figure_style(
        fig,
        ax,
        title="Best Model Per Family by Dataset",
        xlabel="Dataset",
        ylabel="F1-Score",
        ylim=(0, 1.12),
        xlim=(-0.55, len(datasets) - 0.45),
    )
    apply_common_legend_style(fig, ax, ncols=3)
    finalize_figure(fig)

    output_path = outdir / f"{prefix}.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        from IPython.display import display

        display(fig)
    plt.close(fig)

    return summary, output_path


def plot_best_models_by_dataset_profile(
    dataset_specs,
    metric="test_f1",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="best_models_profile",
):
    """Compare best family scores within each dataset using grouped bars."""
    summary = extract_best_model_summary(dataset_specs, metric=metric)
    summary, datasets = apply_dataset_order(
        summary,
        sort_columns=["dataset", "model_family"],
    )
    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    families = [
        ("Best Classical", "#0072B2"),
        ("Best Quantum", "#56B4E9"),
        ("Best Classifier-Only", "#CC79A7"),
    ]
    x = np.arange(len(datasets)) * 1.25
    width = 0.25
    offsets = (np.arange(len(families)) - (len(families) - 1) / 2) * 0.25
    fig, ax = plt.subplots(figsize=(13.8, 6.5))
    fig.patch.set_facecolor(FIGURE_FACE)

    for offset, (family, color) in zip(offsets, families):
        subset = (
            summary[summary["model_family"] == family]
            .set_index("dataset")
            .reindex(datasets)
        )
        values = subset["score"].to_numpy(dtype=float)
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            alpha=0.9,
            zorder=2,
            label=family,
        )
        for bar in bars:
            score = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                score + 0.018,
                f"{score:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#1F1F1F",
                zorder=4,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=11)
    apply_common_figure_style(
        fig,
        ax,
        title="Best Model Performance by Dataset",
        xlabel="Dataset",
        ylabel="F1-Score",
        ylim=(0, 1.08),
        xlim=(-0.65, x[-1] + 0.65),
        title_size=14,
    )
    apply_common_legend_style(fig, ax, ncols=3, y_anchor=0.947)
    finalize_figure(fig)

    output_path = outdir / f"{prefix}.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        from IPython.display import display

        display(fig)
    plt.close(fig)

    return summary, output_path


def summarize_readout_differences(dataset_specs, readout_name, metric="test_f1"):
    results = build_results_frame(dataset_specs, metric=metric)
    subset = results[results["readout"] == readout_name].copy()
    if subset.empty:
        raise ValueError(
            f"Readout '{readout_name}' was not found. Available readouts: {sorted(results['readout'].unique())}"
        )

    classical_means = (
        subset[subset["source_type"] == "classical"]
        .groupby("dataset", as_index=False)["score"]
        .mean()
        .rename(columns={"score": "classical_mean_score"})
    )
    quantum_means = (
        subset[subset["source_type"] == "quantum"]
        .groupby("dataset", as_index=False)["score"]
        .mean()
        .rename(columns={"score": "quantum_mean_score"})
    )
    baseline_scores = (
        subset[subset["source_type"] == "baseline"][["dataset", "score"]]
        .rename(columns={"score": "baseline_score"})
        .drop_duplicates(subset=["dataset"])
    )

    summary = classical_means.merge(quantum_means, on="dataset", how="outer")
    summary = summary.merge(baseline_scores, on="dataset", how="left")
    summary["classical_minus_baseline"] = (
        summary["classical_mean_score"] - summary["baseline_score"]
    )
    summary["quantum_minus_baseline"] = (
        summary["quantum_mean_score"] - summary["baseline_score"]
    )
    summary["quantum_minus_classical"] = (
        summary["quantum_mean_score"] - summary["classical_mean_score"]
    )
    summary.insert(0, "readout", readout_name)

    ordered, _ = apply_dataset_order(summary)
    return ordered


def summarize_best_model_differences(dataset_specs, metric="test_f1"):
    summary = extract_best_model_summary(dataset_specs, metric=metric)
    pivot = summary.pivot(index="dataset", columns="model_family").reindex(
        columns=[
            ("score", "Best Classical"),
            ("score", "Best Quantum"),
            ("score", "Best Classifier-Only"),
            ("config_label", "Best Classical"),
            ("config_label", "Best Quantum"),
            ("config_label", "Best Classifier-Only"),
        ]
    )
    pivot.columns = [
        "best_classical_score",
        "best_quantum_score",
        "best_classifier_only_score",
        "best_classical_config",
        "best_quantum_config",
        "best_classifier_only_config",
    ]
    pivot = pivot.reset_index()

    pivot["classical_minus_classifier_only"] = (
        pivot["best_classical_score"] - pivot["best_classifier_only_score"]
    )
    pivot["quantum_minus_classifier_only"] = (
        pivot["best_quantum_score"] - pivot["best_classifier_only_score"]
    )
    pivot["quantum_minus_classical"] = (
        pivot["best_quantum_score"] - pivot["best_classical_score"]
    )

    summary = (
        summary[["dataset", "group"]]
        .drop_duplicates()
        .merge(pivot, on="dataset", how="right")
    )
    ordered, _ = apply_dataset_order(summary)
    return ordered


def summarize_best_reservoirs_vs_difficulty(dataset_specs, metric="test_f1"):
    score_columns = [
        "accuracy_score",
        "recall_score",
        "precision_score",
        "f1_score",
    ]
    results = build_results_frame(dataset_specs, metric=metric)
    baseline_summary = (
        results[results["source_type"] == "baseline"]
        .groupby("dataset", as_index=False)["score"]
        .mean()
        .rename(columns={"score": "mean_classifier_only_score"})
    )
    baseline_summary["difficulty_score"] = (
        1.0 - baseline_summary["mean_classifier_only_score"]
    )

    best_summary = extract_best_model_summary(dataset_specs, metric=metric)
    best_classifier_only = best_summary[
        best_summary["model_family"] == "Best Classifier-Only"
    ][["dataset", "score", "config_label", *score_columns]].rename(
        columns={
            "score": "best_classifier_only_score",
            "config_label": "best_classifier_only_config",
            "accuracy_score": "classifier_only_accuracy",
            "recall_score": "classifier_only_recall",
            "precision_score": "classifier_only_precision",
            "f1_score": "classifier_only_f1",
        }
    )
    best_reservoirs = best_summary[
        best_summary["model_family"].isin(["Best Classical", "Best Quantum"])
    ].copy()
    best_reservoirs = best_reservoirs.rename(
        columns={
            "score": "best_reservoir_score",
            "config_label": "best_config_label",
            "architecture_label": "best_architecture_label",
            "accuracy_score": "best_accuracy",
            "recall_score": "best_recall",
            "precision_score": "best_precision",
            "f1_score": "best_f1",
        }
    )

    summary = baseline_summary.merge(
        best_reservoirs[
            [
                "dataset",
                "group",
                "model_family",
                "best_reservoir_score",
                "best_config_label",
                "best_architecture_label",
                "best_readout",
                "best_accuracy",
                "best_recall",
                "best_precision",
                "best_f1",
            ]
        ],
        on="dataset",
        how="inner",
    )
    summary = summary.merge(best_classifier_only, on="dataset", how="left")

    summary = summary.sort_values(
        ["difficulty_score", "model_family"], ascending=[True, True]
    ).reset_index(drop=True)
    return summary


def plot_readout_difference_summary(
    dataset_specs,
    readout_name,
    metric="test_f1",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="readout_difference",
):
    summary = summarize_readout_differences(
        dataset_specs=dataset_specs,
        readout_name=readout_name,
        metric=metric,
    )

    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    metric_columns = [
        "classical_minus_baseline",
        "quantum_minus_baseline",
        "quantum_minus_classical",
    ]
    metric_labels = {
        "classical_minus_baseline": "Classical - Baseline",
        "quantum_minus_baseline": "Quantum - Baseline",
        "quantum_minus_classical": "Quantum - Classical",
    }

    fig, ax = plt.subplots(figsize=(11.8, 6.4))
    x = np.arange(len(summary["dataset"]))
    width = 0.24
    offsets = (np.arange(len(metric_columns)) - (len(metric_columns) - 1) / 2) * width

    apply_alternating_category_bands(ax, x)

    for i, column in enumerate(metric_columns):
        values = summary[column].to_numpy(dtype=float)
        bars = ax.bar(
            x + offsets[i],
            values,
            width=width,
            color=DIFFERENCE_COLORS[column],
            edgecolor="black",
            linewidth=0.6,
            label=metric_labels[column],
        )
        apply_bar_style(bars)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)

    ax.axhline(0, color="black", linewidth=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["dataset"])
    apply_common_figure_style(
        fig,
        ax,
        title=f"{readout_name}: Performance Gaps vs Baseline",
        xlabel="Dataset",
        ylabel="F1-score difference",
    )
    apply_common_legend_style(fig, ax, ncols=3)
    finalize_figure(fig)

    slug = readout_name.lower().replace(" ", "_")
    output_path = outdir / f"{prefix}_{slug}.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        from IPython.display import display

        display(fig)
    plt.close(fig)

    return summary, output_path


def plot_best_reservoirs_vs_difficulty(
    dataset_specs,
    metric="test_f1",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="best_reservoirs_vs_difficulty",
    show_config_table=True,
    family_colors=None,
    figsize=None,
    legend_order=None,
):
    summary = summarize_best_reservoirs_vs_difficulty(dataset_specs, metric=metric)
    figure_background = "#FFFFFF"

    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    family_order = ["Best Classical", "Best Quantum"]
    default_family_colors = {
        "Best Classical": "#0072B2",
        "Best Quantum": "#56B4E9",
        "Best Classifier-Only": "#CC79A7",
    }
    if family_colors is None:
        family_colors = default_family_colors
    else:
        family_colors = {**default_family_colors, **family_colors}
    marker_map = {
        "Best Classical": "o",
        "Best Quantum": "D",
        "Best Classifier-Only": "s",
    }
    pivot = summary.pivot(
        index="dataset", columns="model_family", values="best_reservoir_score"
    )
    difficulty = (
        summary[
            [
                "dataset",
                "difficulty_score",
                "mean_classifier_only_score",
                "best_classifier_only_score",
            ]
        ]
        .drop_duplicates(subset=["dataset"])
        .set_index("dataset")
        .join(pivot)
        .sort_values("difficulty_score")
    )
    x = difficulty["difficulty_score"].to_numpy(dtype=float)
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    x_pad = max(0.02, 0.08 * (x_max - x_min if x_max > x_min else 1.0))

    if show_config_table:
        fig = plt.figure(figsize=figsize or (17.4, 7.2))
        grid = fig.add_gridspec(1, 2, width_ratios=[3.25, 2.75], wspace=0.13)
        ax_performance = fig.add_subplot(grid[0, 0])
        ax_table = fig.add_subplot(grid[0, 1])
    else:
        fig, ax_performance = plt.subplots(figsize=figsize or (10.4, 6.2))
        ax_table = None
    fig.patch.set_facecolor(figure_background)

    ax_performance.set_facecolor(figure_background)
    ax_performance.grid(axis="y", color=GRID_COLOR, alpha=0.2, linewidth=0.9, zorder=0)
    ax_performance.spines["top"].set_visible(False)
    ax_performance.spines["right"].set_visible(False)
    ax_performance.spines["left"].set_color(SPINE_COLOR)
    ax_performance.spines["bottom"].set_color(SPINE_COLOR)
    if ax_table is not None:
        ax_table.set_facecolor(AX_FACE)

    for model_family in family_order:
        y = difficulty[model_family].to_numpy(dtype=float)
        ax_performance.plot(
            x,
            y,
            color=family_colors[model_family],
            linewidth=2.2,
            marker=marker_map[model_family],
            markersize=8,
            markerfacecolor=family_colors[model_family],
            markeredgecolor="#1F1F1F",
            markeredgewidth=0.9,
            label=model_family,
            zorder=3,
        )

    baseline = difficulty["best_classifier_only_score"].to_numpy(dtype=float)
    ax_performance.plot(
        x,
        baseline,
        color=family_colors["Best Classifier-Only"],
        linewidth=2.0,
        linestyle="--",
        marker=marker_map["Best Classifier-Only"],
        markersize=7,
        markerfacecolor=family_colors["Best Classifier-Only"],
        markeredgecolor="#1F1F1F",
        markeredgewidth=0.9,
        label="Best Classifier-Only",
        zorder=3,
    )
    label_reference = np.column_stack(
        [
            difficulty["Best Classical"].to_numpy(dtype=float),
            difficulty["Best Quantum"].to_numpy(dtype=float),
            baseline,
        ]
    )
    for dataset, value, y_values in zip(difficulty.index, x, label_reference):
        label_y = float(np.nanmax(y_values)) + 0.035
        va = "bottom"
        if label_y > 0.96:
            label_y = float(np.nanmax(y_values)) - 0.065
            va = "top"

        ax_performance.annotate(
            str(dataset).replace(" Sub ", " Sub\n"),
            xy=(value, label_y),
            ha="center",
            va=va,
            fontsize=9.5,
            color="#333333",
            path_effects=[pe.withStroke(linewidth=3, foreground=AX_FACE)],
            zorder=4,
        )
    # all_scores = np.column_stack(
    #     [
    #         difficulty["Best Classical"].to_numpy(dtype=float),
    #         difficulty["Best Quantum"].to_numpy(dtype=float),
    #         baseline,
    #     ]
    # )
    # score_min = max(0, float(np.nanmin(all_scores)) - 0.04)
    # score_max = min(1.02, float(np.nanmax(all_scores)) + 0.04)

    ax_performance.set_title("Absolute Performance", fontsize=12, pad=9)
    ax_performance.set_ylabel("F1-Score", fontsize=12)
    ax_performance.set_xlim(x_min - x_pad, x_max + x_pad)
    ax_performance.set_ylim(0, 1)
    ax_performance.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax_performance.tick_params(axis="x", labelsize=11)
    ax_performance.set_xlabel("Dataset Difficulty", fontsize=12, labelpad=10)
    ax_performance.tick_params(axis="y", labelsize=11)

    fig.suptitle(
        "Best Performance per Paradigm vs Dataset Difficulty", fontsize=14, y=0.985
    )
    handles, labels = ax_performance.get_legend_handles_labels()
    if legend_order is not None:
        legend_items = dict(zip(labels, handles))
        unknown_labels = set(legend_order) - set(legend_items)
        if unknown_labels:
            raise ValueError(f"Unknown legend labels: {sorted(unknown_labels)}")
        handles = [legend_items[label] for label in legend_order]
        labels = list(legend_order)
    fig.legend(
        handles,
        labels,
        frameon=True,
        fancybox=True,
        framealpha=0.95,
        edgecolor=LEGEND_EDGE,
        ncols=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.947),
    )

    if ax_table is not None:
        ax_table.axis("off")
        ax_table.text(
            0.5,
            0.98,
            "Best Configurations",
            ha="center",
            va="top",
            fontsize=11.5,
            fontweight="bold",
            color="#1F1F1F",
            transform=ax_table.transAxes,
        )

        dataset_order = (
            summary[["dataset", "difficulty_score"]]
            .drop_duplicates()
            .sort_values("difficulty_score")["dataset"]
            .tolist()
        )

        table_rows = []
        for dataset in dataset_order:
            subset = summary[summary["dataset"] == dataset].copy()
            if subset.empty:
                continue

            difficulty_score = float(subset["difficulty_score"].iloc[0])
            classical_row = subset[subset["model_family"] == "Best Classical"]
            quantum_row = subset[subset["model_family"] == "Best Quantum"]
            if classical_row.empty or quantum_row.empty:
                continue

            classical_row = classical_row.iloc[0]
            quantum_row = quantum_row.iloc[0]
            classifier_only_config = subset["best_classifier_only_config"].iloc[0]
            classifier_only_score = subset["best_classifier_only_score"].iloc[0]
            table_rows.append(
                [
                    dataset,
                    f"{difficulty_score:.3f}",
                    classifier_only_config
                    if pd.notna(classifier_only_config)
                    else "n/a",
                    f"{classifier_only_score:.3f}"
                    if pd.notna(classifier_only_score)
                    else "n/a",
                    classical_row["best_config_label"],
                    f"{classical_row['best_reservoir_score']:.3f}",
                    quantum_row["best_config_label"],
                    f"{quantum_row['best_reservoir_score']:.3f}",
                ]
            )

        table = ax_table.table(
            cellText=table_rows,
            colLabels=[
                "Dataset",
                "Difficulty",
                "Classifier\nOnly",
                "F1",
                "Best\nClassical",
                "F1",
                "Best\nQuantum",
                "F1",
            ],
            colLoc="center",
            cellLoc="center",
            colWidths=[0.17, 0.11, 0.17, 0.07, 0.17, 0.07, 0.17, 0.07],
            bbox=[0.02, 0.06, 0.96, 0.84],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.1)
        table.scale(1.0, 1.32)

        header_colors = {
            0: "#EAEAEA",
            1: "#EAEAEA",
            2: BEST_MODEL_COLORS["Best Classifier-Only"],
            3: BEST_MODEL_COLORS["Best Classifier-Only"],
            4: BEST_MODEL_COLORS["Best Classical"],
            5: BEST_MODEL_COLORS["Best Classical"],
            6: BEST_MODEL_COLORS["Best Quantum"],
            7: BEST_MODEL_COLORS["Best Quantum"],
        }

        for (row_idx, col_idx), cell in table.get_celld().items():
            cell.set_edgecolor("#D7D7D7")
            cell.set_linewidth(0.8)
            if row_idx == 0:
                cell.set_facecolor(header_colors.get(col_idx, "#EAEAEA"))
                cell.get_text().set_fontweight("bold")
                cell.get_text().set_color("white" if col_idx >= 2 else "#1F1F1F")
            else:
                cell.set_facecolor("#FFFFFF" if row_idx % 2 else "#F4F6F8")
                if col_idx == 0:
                    cell.get_text().set_fontweight("bold")
                    cell.get_text().set_ha("left")
                if col_idx in (2, 4, 6):
                    cell.get_text().set_fontweight("bold")

        fig.subplots_adjust(
            left=0.06,
            right=0.985,
            bottom=0.18,
            top=0.83,
            wspace=0.08,
        )
    else:
        fig.subplots_adjust(left=0.10, right=0.985, bottom=0.19, top=0.81)

    output_path = outdir / f"{prefix}.png"
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor=figure_background,
    )
    if "ipykernel" in sys.modules:
        from IPython.display import display

        display(fig)
    plt.close(fig)

    return summary, output_path


def plot_readout_difference_lollipop_summary(
    dataset_specs,
    readout_name,
    metric="test_f1",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="readout_difference_lollipop",
):
    """Show each model comparison as a minimalist zero-centered bar profile."""
    summary = summarize_readout_differences(
        dataset_specs=dataset_specs,
        readout_name=readout_name,
        metric=metric,
    )

    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    comparisons = [
        (
            "classical_minus_baseline",
            "Classical - Baseline",
            "#0072B2",
        ),
        (
            "quantum_minus_baseline",
            "Quantum - Baseline",
            "#56B4E9",
        ),
        (
            "quantum_minus_classical",
            "Quantum - Classical",
            "#CC79A7",
        ),
    ]
    all_values = summary[[column for column, *_ in comparisons]].to_numpy(dtype=float)
    finite_values = all_values[np.isfinite(all_values)]
    value_limit = max(0.05, float(np.max(np.abs(finite_values))) + 0.025)
    value_limit = np.ceil(value_limit * 20) / 20
    label_offset = value_limit * 0.045
    x = np.arange(len(summary))

    fig, axes = plt.subplots(
        ncols=len(comparisons),
        figsize=(15.8, 5.8),
        sharey=True,
        gridspec_kw={"wspace": 0.08},
    )
    fig.patch.set_facecolor(FIGURE_FACE)

    for index, (ax, (column, title, color)) in enumerate(zip(axes, comparisons)):
        values = summary[column].to_numpy(dtype=float)
        valid = np.isfinite(values)

        ax.axhline(0, color=SPINE_COLOR, linewidth=1.1, linestyle="--", zorder=1)
        bars = ax.bar(
            x[valid],
            values[valid],
            width=0.48,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            alpha=0.9,
            zorder=2,
        )
        apply_bar_style(bars)

        for x_value, value in zip(x[valid], values[valid]):
            ax.text(
                x_value,
                value + (label_offset if value >= 0 else -label_offset),
                f"{value:+.3f}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=8.5,
                color="#1F1F1F",
                zorder=4,
            )

        ax.set_title(title, color="#303030", fontsize=11.5, fontweight="normal", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(summary["dataset"], rotation=25, ha="right", fontsize=10)
        ax.set_xlim(-0.55, len(summary) - 0.45)
        ax.set_ylim(-value_limit, value_limit)
        ax.set_facecolor(AX_FACE)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SPINE_COLOR)
        ax.spines["bottom"].set_color(SPINE_COLOR)
        ax.grid(axis="y", alpha=0.2, color=GRID_COLOR, linewidth=0.9, zorder=0)
        ax.set_xlabel("Dataset")
        if index == 0:
            ax.set_ylabel("F1-Score Difference")

    fig.suptitle(
        f"{readout_name}: Performance Differences",
        fontsize=14,
        y=0.985,
    )
    # fig.text(
    #     0.5,
    #     0.925,
    #     "Positive values favor the model named first; negative values favor the reference.",
    #     ha="center",
    #     fontsize=9.5,
    #     color="#4F4F4F",
    # )
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.19, top=0.84, wspace=0.08)

    slug = readout_name.lower().replace(" ", "_")
    output_path = outdir / f"{prefix}_{slug}.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        from IPython.display import display

        display(fig)
    plt.close(fig)

    return summary, output_path


def plot_best_model_difference_summary(
    dataset_specs,
    metric="test_f1",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="best_model_difference",
):
    summary = summarize_best_model_differences(dataset_specs, metric=metric)

    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    metric_columns = [
        "classical_minus_classifier_only",
        "quantum_minus_classifier_only",
        "quantum_minus_classical",
    ]
    metric_labels = {
        "classical_minus_classifier_only": "Best Classical - Best Classifier-Only",
        "quantum_minus_classifier_only": "Best Quantum - Best Classifier-Only",
        "quantum_minus_classical": "Best Quantum - Best Classical",
    }
    config_columns = {
        "classical_minus_classifier_only": "best_classical_config",
        "quantum_minus_classifier_only": "best_quantum_config",
        "quantum_minus_classical": None,
    }
    config_labels = {
        "quantum_minus_classical": "QR vs CR",
    }

    fig, ax = plt.subplots(figsize=(13.8, 7.4))
    x = np.arange(len(summary["dataset"]))
    width = 0.24
    offsets = (np.arange(len(metric_columns)) - (len(metric_columns) - 1) / 2) * width

    apply_alternating_category_bands(ax, x)

    all_values = summary[metric_columns].to_numpy(dtype=float).ravel()
    finite_values = all_values[np.isfinite(all_values)]
    value_span = max(float(np.max(np.abs(finite_values))), 0.05)
    ylim = (-value_span - 0.12, value_span + 0.12)
    config_step = 0.05
    score_step = 0.012

    for i, column in enumerate(metric_columns):
        values = summary[column].to_numpy(dtype=float)
        bars = ax.bar(
            x + offsets[i],
            values,
            width=width,
            color=DIFFERENCE_COLORS[column],
            edgecolor="#1F1F1F",
            linewidth=0.9,
            label=metric_labels[column],
            zorder=3,
        )
        apply_bar_style(bars)

        for j, bar in enumerate(bars):
            value = bar.get_height()
            score_y = value + score_step if value >= 0 else value - score_step
            score_va = "bottom" if value >= 0 else "top"
            config_y = value + config_step if value >= 0 else value - config_step
            config_va = "bottom" if value >= 0 else "top"
            config_text = config_labels.get(column)
            if config_text is None:
                config_text = summary.iloc[j][config_columns[column]]

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                score_y,
                f"{value:.3f}",
                ha="center",
                va=score_va,
                fontsize=8.5,
                color="#1F1F1F",
                zorder=5,
            )
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                config_y,
                config_text,
                ha="center",
                va=config_va,
                fontsize=8.4,
                color="#1F1F1F",
                bbox={
                    "boxstyle": "round,pad=0.28,rounding_size=0.15",
                    "facecolor": "#FFFFFF",
                    "edgecolor": DIFFERENCE_COLORS[column],
                    "linewidth": 1.0,
                },
                zorder=6,
            )

    ax.axhline(0, color="#1F1F1F", linewidth=1.0, alpha=0.8, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["dataset"], fontsize=12)
    apply_common_figure_style(
        fig,
        ax,
        title="Best Model Performance Gaps by Dataset",
        xlabel="Dataset",
        ylabel="F1-Score Difference",
        ylim=ylim,
        xlim=(-0.55, len(summary["dataset"]) - 0.45),
    )
    apply_common_legend_style(fig, ax, ncols=3)
    finalize_figure(fig)

    output_path = outdir / f"{prefix}.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        from IPython.display import display

        display(fig)
    plt.close(fig)

    return summary, output_path


def plot_best_model_difference_profile(
    dataset_specs,
    metric="test_f1",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="best_model_difference_profile",
):
    """Plot best-model performance gaps in three restrained bar panels."""
    summary = summarize_best_model_differences(dataset_specs, metric=metric)
    summary, datasets = apply_dataset_order(summary)
    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    comparisons = [
        (
            "classical_minus_classifier_only",
            "Best Classical - Classifier-Only",
            "#0072B2",
        ),
        (
            "quantum_minus_classifier_only",
            "Best Quantum - Classifier-Only",
            "#56B4E9",
        ),
        (
            "quantum_minus_classical",
            "Best Quantum - Best Classical",
            "#CC79A7",
        ),
    ]
    all_values = summary[[column for column, *_ in comparisons]].to_numpy(dtype=float)
    finite_values = all_values[np.isfinite(all_values)]
    value_limit = max(0.05, float(np.max(np.abs(finite_values))) + 0.025)
    value_limit = np.ceil(value_limit * 20) / 20
    label_offset = value_limit * 0.045
    x = np.arange(len(datasets))

    fig, axes = plt.subplots(
        ncols=len(comparisons),
        figsize=(15.8, 5.8),
        sharey=True,
        gridspec_kw={"wspace": 0.08},
    )
    fig.patch.set_facecolor(FIGURE_FACE)

    for index, (ax, (column, title, color)) in enumerate(zip(axes, comparisons)):
        values = summary[column].to_numpy(dtype=float)
        valid = np.isfinite(values)
        ax.axhline(0, color=SPINE_COLOR, linewidth=1.1, linestyle="--", zorder=1)
        bars = ax.bar(
            x[valid],
            values[valid],
            width=0.48,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            alpha=0.9,
            zorder=2,
        )
        apply_bar_style(bars)

        for x_value, value in zip(x[valid], values[valid]):
            ax.text(
                x_value,
                value + (label_offset if value >= 0 else -label_offset),
                f"{value:+.3f}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=8.5,
                color="#1F1F1F",
                zorder=4,
            )

        ax.set_title(title, color="#303030", fontsize=11.5, fontweight="normal", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=25, ha="right", fontsize=10)
        ax.set_xlim(-0.55, len(datasets) - 0.45)
        ax.set_ylim(-value_limit, value_limit)
        ax.set_facecolor(AX_FACE)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SPINE_COLOR)
        ax.spines["bottom"].set_color(SPINE_COLOR)
        ax.grid(axis="y", alpha=0.2, color=GRID_COLOR, linewidth=0.9, zorder=0)
        ax.set_xlabel("Dataset")
        if index == 0:
            ax.set_ylabel("F1-Score Difference")

    fig.suptitle("Best-Model Performance Differences", fontsize=14, y=0.985)
    fig.text(
        0.5,
        0.925,
        "Positive values favor the model named first; negative values favor the reference.",
        ha="center",
        fontsize=9.5,
        color="#4F4F4F",
    )
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.19, top=0.84, wspace=0.08)

    output_path = outdir / f"{prefix}.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        from IPython.display import display

        display(fig)
    plt.close(fig)

    return summary, output_path


def plot_dataset_bars_by_readout(
    dataset_specs,
    metric="test_f1",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="base_datasets",
):
    results = build_results_frame(dataset_specs, metric=metric)

    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    datasets = ordered_dataset_labels(results["dataset"])
    model_order = (
        results[["model_order", "model_label"]]
        .drop_duplicates()
        .sort_values("model_order")
    )
    display_labels = [
        format_reservoir_architecture_label(row.model_order, row.model_label)
        for row in model_order.itertuples(index=False)
    ]
    output_paths = []

    for readout_name in READOUT_ORDER:
        subset = results[results["readout"] == readout_name]
        if subset.empty:
            continue

        pivot = (
            subset.pivot(index="model_label", columns="dataset", values="score")
            .reindex(model_order["model_label"])
            .reindex(columns=datasets)
        )

        fig, ax = plt.subplots(figsize=(13.8, 7.0))
        x = np.arange(len(pivot.index))
        width = 0.8 / max(len(datasets), 1)
        offsets = (np.arange(len(datasets)) - (len(datasets) - 1) / 2) * width

        for i, dataset in enumerate(datasets):
            if dataset not in pivot.columns:
                continue

            values = pivot[dataset].to_numpy(dtype=float)
            mask = np.isfinite(values)
            bars = ax.bar(
                x[mask] + offsets[i],
                values[mask],
                width=width,
                color=DATASET_COLORS.get(dataset, "#999999"),
                edgecolor="black",
                linewidth=0.6,
                label=dataset,
            )
            apply_bar_style(bars)
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=3)

        ax.margins(x=0)
        ax.set_xticks(x)
        apply_architecture_group_styling(ax, model_order, display_labels)
        apply_common_figure_style(
            fig,
            ax,
            title=f"{readout_name}: Dataset Comparison by Architecture",
            xlabel="Reservoir Architecture",
            ylabel="F1-Score",
            ylim=(0, 1),
            xlim=(-0.5, len(pivot.index) - 0.5),
        )
        apply_common_legend_style(fig, ax, ncols=min(len(datasets), 4))
        finalize_figure(fig)

        slug = readout_name.lower().replace(" ", "_")
        output_path = outdir / f"{prefix}_{slug}.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        output_paths.append(output_path)
        if "ipykernel" in sys.modules:
            from IPython.display import display

            display(fig)
        plt.close(fig)

    return results, output_paths


def plot_dataset_trends_by_architecture(
    dataset_specs,
    metric="test_f1",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="base_dataset_trends",
    layout="vertical",
):
    """Plot absolute performance and reservoir improvement for each readout.

    Set ``layout="horizontal"`` to place the two panels next to each other.
    The default ``layout="vertical"`` preserves the original stacked output.
    """
    if layout not in {"vertical", "horizontal"}:
        raise ValueError(f"layout must be 'vertical' or 'horizontal', got {layout!r}.")

    results = build_results_frame(dataset_specs, metric=metric)

    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    datasets = ordered_dataset_labels(results["dataset"])
    model_order = (
        results[["model_order", "model_label"]]
        .drop_duplicates()
        .sort_values("model_order")
    )
    display_labels = [
        format_reservoir_architecture_label(row.model_order, row.model_label)
        for row in model_order.itertuples(index=False)
    ]
    trend_display_labels = [
        label.replace(" (", "\n(") if " (" in label else label
        for label in display_labels
    ]
    baseline_models = model_order.loc[model_order["model_order"] < 0, "model_label"]
    if baseline_models.empty:
        raise ValueError(
            "Dataset trend plots require a Classifier-Only baseline in dataset_specs."
        )
    baseline_model = baseline_models.iloc[0]

    output_paths = []
    x = np.arange(len(model_order))
    figure_background = "#FFFFFF"

    for readout_name in READOUT_ORDER:
        subset = results[results["readout"] == readout_name]
        if subset.empty:
            continue

        pivot = (
            subset.pivot(index="model_label", columns="dataset", values="score")
            .reindex(model_order["model_label"])
            .reindex(columns=datasets)
        )
        improvement = pivot.subtract(pivot.loc[baseline_model], axis="columns")

        if layout == "horizontal":
            fig, (absolute_ax, improvement_ax) = plt.subplots(
                ncols=2,
                figsize=(16.8, 6.8),
                sharex=True,
                gridspec_kw={"wspace": 0.18},
            )
        else:
            factor = 0.7
            fig, (absolute_ax, improvement_ax) = plt.subplots(
                nrows=2,
                figsize=(12 * factor, 14.2 * factor),
                sharex=True,
                gridspec_kw={"hspace": 0.30},
            )

        for dataset in datasets:
            color = DATASET_COLORS.get(dataset, "#FFFBFB")
            values = pivot[dataset].to_numpy(dtype=float)
            valid = np.isfinite(values)
            absolute_ax.plot(
                x[valid],
                values[valid],
                color=color,
                marker="o",
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=1.0,
                linewidth=2.3,
                label=dataset,
                zorder=3,
            )

            deltas = improvement[dataset].to_numpy(dtype=float)
            valid = np.isfinite(deltas)
            improvement_ax.plot(
                x[valid],
                deltas[valid],
                color=color,
                marker="o",
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=1.0,
                linewidth=2.3,
                zorder=3,
            )

        for ax in (absolute_ax, improvement_ax):
            ax.set_xticks(x)
            tick_texts = apply_architecture_group_styling(
                ax,
                model_order,
                trend_display_labels,
            )
            for text in tick_texts:
                text.set_fontsize(10)
            ax.set_xlim(-0.5, len(model_order) - 0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(SPINE_COLOR)
            ax.spines["bottom"].set_color(SPINE_COLOR)
            ax.grid(axis="y", alpha=0.2, color=GRID_COLOR, linewidth=0.9, zorder=1)
            ax.set_facecolor(AX_FACE)
            ax.set_xlabel("Reservoir Architecture")

        absolute_ax.tick_params(axis="x", labelbottom=True)
        for text in absolute_ax.get_xticklabels():
            if text.get_text() == "Classifier-Only":
                text.set_fontweight("bold")

        absolute_ax.set_ylim(0, 1)
        absolute_ax.set_ylabel("F1-Score")
        absolute_ax.set_title("Absolute Performance", fontsize=12, pad=10)

        max_abs_delta = np.nanmax(np.abs(improvement.to_numpy(dtype=float)))
        delta_limit = max(0.05, np.ceil((max_abs_delta + 0.02) * 20) / 20)
        improvement_ax.set_ylim(-delta_limit, delta_limit)
        improvement_ax.axhline(
            0, color=SPINE_COLOR, linewidth=1.1, linestyle="--", zorder=2
        )
        improvement_ax.set_ylabel("F1-Score Change from Classifier-Only")
        improvement_ax.set_title("Reservoir Benefit", fontsize=12, pad=10)

        fig.patch.set_facecolor(figure_background)
        fig.suptitle(
            f"{readout_name}: Performance Trends by Reservoir Architecture",
            fontsize=15,
            y=0.985,
        )
        handles, labels = absolute_ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            frameon=True,
            fancybox=True,
            framealpha=0.95,
            edgecolor=LEGEND_EDGE,
            ncols=min(len(datasets), 5),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.944),
        )
        if layout == "horizontal":
            fig.subplots_adjust(
                left=0.065,
                right=0.985,
                bottom=0.16,
                top=0.81,
                wspace=0.18,
            )
        else:
            fig.subplots_adjust(
                left=0.11,
                right=0.985,
                bottom=0.08,
                top=0.86,
                hspace=0.90,
            )

        slug = readout_name.lower().replace(" ", "_")
        output_path = outdir / f"{prefix}_{slug}.png"
        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            facecolor=figure_background,
        )
        output_paths.append(output_path)
        if "ipykernel" in sys.modules:
            from IPython.display import display

            display(fig)
        plt.close(fig)

    return results, output_paths


def plot_reservoir_benefit_by_architecture(
    results,
    *,
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="reservoir_benefit_only",
    figsize=(10, 6),
    show=True,
):
    """Plot only the reservoir-benefit panel for each classifier.

    ``results`` should be the architecture-level dataframe returned by
    :func:`build_results_frame` or :func:`plot_dataset_trends_by_architecture`.
    One figure is saved for every available readout.
    """
    required = {"dataset", "readout", "model_order", "model_label", "score"}
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"Missing dataframe columns: {sorted(missing)}")

    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    datasets = ordered_dataset_labels(results["dataset"])
    model_order = (
        results[["model_order", "model_label"]]
        .drop_duplicates()
        .sort_values("model_order")
    )
    display_labels = [
        format_reservoir_architecture_label(row.model_order, row.model_label)
        for row in model_order.itertuples(index=False)
    ]
    trend_display_labels = [
        label.replace(" (", "\n(") if " (" in label else label
        for label in display_labels
    ]
    baseline_models = model_order.loc[model_order["model_order"] < 0, "model_label"]
    if baseline_models.empty:
        raise ValueError("Reservoir-benefit plots require a Classifier-Only baseline.")
    baseline_model = baseline_models.iloc[0]

    x = np.arange(len(model_order))
    output_paths = {}
    figure_background = "#FFFFFF"

    for readout_name in READOUT_ORDER:
        subset = results[results["readout"] == readout_name]
        if subset.empty:
            continue

        pivot = (
            subset.pivot(index="model_label", columns="dataset", values="score")
            .reindex(model_order["model_label"])
            .reindex(columns=datasets)
        )
        improvement = pivot.subtract(pivot.loc[baseline_model], axis="columns")

        fig, ax = plt.subplots(figsize=figsize, facecolor=figure_background)
        fig.patch.set_facecolor(figure_background)
        for dataset in datasets:
            deltas = improvement[dataset].to_numpy(dtype=float)
            valid = np.isfinite(deltas)
            ax.plot(
                x[valid],
                deltas[valid],
                color=DATASET_COLORS.get(dataset, "#999999"),
                marker="o",
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=1.0,
                linewidth=2.3,
                label=dataset,
                zorder=3,
            )

        ax.set_xticks(x)
        tick_texts = apply_architecture_group_styling(
            ax,
            model_order,
            trend_display_labels,
        )
        for text in tick_texts:
            text.set_fontsize(10)
        ax.set_xlim(-0.5, len(model_order) - 0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SPINE_COLOR)
        ax.spines["bottom"].set_color(SPINE_COLOR)
        ax.grid(axis="y", alpha=0.2, color=GRID_COLOR, linewidth=0.9, zorder=1)
        ax.set_facecolor(figure_background)
        ax.set_xlabel("Reservoir Architecture")

        max_abs_delta = np.nanmax(np.abs(improvement.to_numpy(dtype=float)))
        delta_limit = max(0.05, np.ceil((max_abs_delta + 0.02) * 20) / 20)
        ax.set_ylim(-delta_limit, delta_limit)
        ax.axhline(
            0,
            color="#333333",
            linewidth=2.2,
            linestyle="--",
            zorder=2,
        )
        ax.set_ylabel("F1-Score Change from Classifier-Only")
        ax.set_title("Reservoir Benefit", fontsize=12, pad=10)

        fig.suptitle(
            f"{readout_name}: Performance Trends by Reservoir Architecture",
            fontsize=15,
            y=0.985,
        )
        fig.legend(
            *ax.get_legend_handles_labels(),
            frameon=True,
            fancybox=True,
            framealpha=0.95,
            edgecolor=LEGEND_EDGE,
            ncols=min(len(datasets), 5),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.925),
        )
        fig.subplots_adjust(left=0.105, right=0.985, bottom=0.17, top=0.78)

        slug = readout_name.lower().replace(" ", "_")
        paths = {ext: outdir / f"{prefix}_{slug}.{ext}" for ext in ["png", "svg"]}
        fig.savefig(paths["png"], dpi=300, facecolor=figure_background)
        fig.savefig(paths["svg"], facecolor=figure_background)
        output_paths[readout_name] = paths

        if show:
            plt.show()
        plt.close(fig)

    return results, output_paths


def plot_dataset_trends_with_boxplots(
    dataset_specs,
    metric="test_f1",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="architecture_trends_with_boxplots",
):
    """Combine dataset trajectories with architecture-wise score distributions."""
    results = build_results_frame(dataset_specs, metric=metric)
    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    datasets = ordered_dataset_labels(results["dataset"])
    model_order = (
        results[["model_order", "model_label"]]
        .drop_duplicates()
        .sort_values("model_order")
    )
    display_labels = [
        format_reservoir_architecture_label(row.model_order, row.model_label)
        for row in model_order.itertuples(index=False)
    ]
    trend_display_labels = [
        label.replace(" (", "\n(") if " (" in label else label
        for label in display_labels
    ]
    output_paths = []
    x = np.arange(len(model_order))

    for readout_name in READOUT_ORDER:
        subset = results[results["readout"] == readout_name]
        if subset.empty:
            continue

        pivot = (
            subset.pivot(index="model_label", columns="dataset", values="score")
            .reindex(model_order["model_label"])
            .reindex(columns=datasets)
        )
        fig = plt.figure(figsize=(17.0, 6.8))
        grid = fig.add_gridspec(1, 2, width_ratios=[2.1, 1.0], wspace=0.10)
        trend_ax = fig.add_subplot(grid[0, 0])
        box_ax = fig.add_subplot(grid[0, 1], sharey=trend_ax)
        fig.patch.set_facecolor(FIGURE_FACE)

        for dataset in datasets:
            values = pivot[dataset].to_numpy(dtype=float)
            valid = np.isfinite(values)
            trend_ax.plot(
                x[valid],
                values[valid],
                color=DATASET_COLORS.get(dataset, "#999999"),
                marker="o",
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=1.0,
                linewidth=2.3,
                label=dataset,
                zorder=3,
            )

        box_data = [
            pivot.loc[model_label].dropna().to_numpy(dtype=float)
            for model_label in model_order["model_label"]
        ]
        boxplot = box_ax.boxplot(
            box_data,
            positions=x,
            widths=0.58,
            patch_artist=True,
            showmeans=True,
            meanline=True,
            medianprops={"color": "#1F1F1F", "linewidth": 1.7},
            meanprops={"color": "#1F1F1F", "linestyle": "--", "linewidth": 1.4},
            whiskerprops={"color": "#5A5A5A", "linewidth": 1.1},
            capprops={"color": "#5A5A5A", "linewidth": 1.1},
            flierprops={"marker": "", "markersize": 0},
        )
        for box in boxplot["boxes"]:
            box.set_facecolor("#E8EBEF")
            box.set_edgecolor("#5A5A5A")
            box.set_linewidth(1.1)

        # Retain dataset identity in the distribution panel with deterministic jitter.
        jitter = np.linspace(-0.12, 0.12, len(datasets))
        for dataset_index, dataset in enumerate(datasets):
            values = pivot[dataset].to_numpy(dtype=float)
            valid = np.isfinite(values)
            box_ax.scatter(
                x[valid] + jitter[dataset_index],
                values[valid],
                s=34,
                color=DATASET_COLORS.get(dataset, "#999999"),
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )

        for ax in (trend_ax, box_ax):
            ax.set_xticks(x)
            tick_texts = apply_architecture_group_styling(
                ax,
                model_order,
                trend_display_labels,
            )
            for text in tick_texts:
                text.set_fontsize(9)
            ax.set_xlim(-0.5, len(model_order) - 0.5)
            ax.set_ylim(0, 1)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(SPINE_COLOR)
            ax.spines["bottom"].set_color(SPINE_COLOR)
            ax.grid(axis="y", alpha=0.2, color=GRID_COLOR, linewidth=0.9, zorder=1)
            ax.set_facecolor(AX_FACE)
            ax.set_xlabel("Reservoir Architecture")

        trend_ax.set_ylabel("F1-Score")
        trend_ax.set_title("Dataset Trends", fontsize=12, pad=10)
        box_ax.set_title("Across-Dataset Distribution", fontsize=12, pad=10)
        box_ax.tick_params(axis="y", labelleft=False)

        fig.suptitle(
            f"{readout_name}: Reservoir Architecture Performance",
            fontsize=15,
            y=0.985,
        )
        handles, labels = trend_ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            frameon=True,
            fancybox=True,
            framealpha=0.95,
            edgecolor=LEGEND_EDGE,
            ncols=min(len(datasets), 5),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.944),
        )
        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.17, top=0.80, wspace=0.10)

        slug = readout_name.lower().replace(" ", "_")
        output_path = outdir / f"{prefix}_{slug}.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        output_paths.append(output_path)
        if "ipykernel" in sys.modules:
            from IPython.display import display

            display(fig)
        plt.close(fig)

    return results, output_paths


def plot_dataset_bars_with_trends_by_readout(
    dataset_specs,
    metric="test_f1",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="base_datasets_with_trends",
):
    """Overlay per-dataset trend lines on grouped architecture bar charts."""
    results = build_results_frame(dataset_specs, metric=metric)
    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    datasets = ordered_dataset_labels(results["dataset"])
    model_order = (
        results[["model_order", "model_label"]]
        .drop_duplicates()
        .sort_values("model_order")
    )
    display_labels = [
        format_reservoir_architecture_label(row.model_order, row.model_label)
        for row in model_order.itertuples(index=False)
    ]
    output_paths = []

    for readout_name in READOUT_ORDER:
        subset = results[results["readout"] == readout_name]
        if subset.empty:
            continue

        pivot = (
            subset.pivot(index="model_label", columns="dataset", values="score")
            .reindex(model_order["model_label"])
            .reindex(columns=datasets)
        )
        fig, ax = plt.subplots(figsize=(13.8, 7.0))
        x = np.arange(len(pivot.index))
        width = 0.8 / max(len(datasets), 1)
        offsets = (np.arange(len(datasets)) - (len(datasets) - 1) / 2) * width

        for index, dataset in enumerate(datasets):
            values = pivot[dataset].to_numpy(dtype=float)
            valid = np.isfinite(values)
            color = DATASET_COLORS.get(dataset, "#999999")
            positions = x + offsets[index]
            bars = ax.bar(
                positions[valid],
                values[valid],
                width=width,
                color=color,
                edgecolor="black",
                linewidth=0.6,
                label=dataset,
                zorder=2,
            )
            apply_bar_style(bars)
            value_labels = ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=4)
            for label in value_labels:
                label.set_zorder(6)

            # Link matching dataset bars so the across-architecture trend is visible.
            ax.plot(
                positions[valid],
                values[valid],
                color=color,
                linewidth=1.8,
                marker="o",
                markersize=4.5,
                markerfacecolor="#FFFFFF",
                markeredgecolor=color,
                markeredgewidth=1.4,
                zorder=5,
            )

        ax.margins(x=0)
        ax.set_xticks(x)
        apply_architecture_group_styling(ax, model_order, display_labels)
        apply_common_figure_style(
            fig,
            ax,
            title=f"{readout_name}: Dataset Comparison by Architecture",
            xlabel="Reservoir Architecture",
            ylabel="F1-Score",
            ylim=(0, 1),
            xlim=(-0.5, len(pivot.index) - 0.5),
        )
        apply_common_legend_style(fig, ax, ncols=min(len(datasets), 4))
        finalize_figure(fig)

        slug = readout_name.lower().replace(" ", "_")
        output_path = outdir / f"{prefix}_{slug}.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        output_paths.append(output_path)
        if "ipykernel" in sys.modules:
            from IPython.display import display

            display(fig)
        plt.close(fig)

    return results, output_paths


def plot_readout_bars_by_dataset(
    dataset_specs,
    metric="test_f1",
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="single_dataset",
):
    results = build_results_frame(dataset_specs, metric=metric)

    outdir = resolve_results_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    model_order = (
        results[["model_order", "model_label"]]
        .drop_duplicates()
        .sort_values("model_order")
    )
    display_labels = [
        format_reservoir_architecture_label(row.model_order, row.model_label)
        for row in model_order.itertuples(index=False)
    ]

    output_paths = []

    for dataset_name in ordered_dataset_labels(results["dataset"]):
        subset = results[results["dataset"] == dataset_name]
        if subset.empty:
            continue

        pivot = (
            subset.pivot(index="model_label", columns="readout", values="score")
            .reindex(model_order["model_label"])
            .reindex(columns=READOUT_ORDER)
        )

        fig, ax = plt.subplots(figsize=(13.8, 7.0))
        x = np.arange(len(pivot.index))
        width = 0.8 / max(len(READOUT_ORDER), 1)
        offsets = (np.arange(len(READOUT_ORDER)) - (len(READOUT_ORDER) - 1) / 2) * width

        for i, readout_name in enumerate(READOUT_ORDER):
            if readout_name not in pivot.columns:
                continue

            values = pivot[readout_name].to_numpy(dtype=float)
            mask = np.isfinite(values)
            bars = ax.bar(
                x[mask] + offsets[i],
                values[mask],
                width=width,
                color=READOUT_COLORS.get(readout_name, "#999999"),
                edgecolor="black",
                linewidth=0.6,
                label=readout_name,
            )
            apply_bar_style(bars)
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=3)

        ax.margins(x=0)
        ax.set_xticks(x)
        apply_architecture_group_styling(ax, model_order, display_labels)
        apply_common_figure_style(
            fig,
            ax,
            title=f"{dataset_name}: Readout Comparison by Architecture",
            xlabel="Reservoir Architecture",
            ylabel="F1-Score",
            ylim=(0, 1),
            xlim=(-0.5, len(pivot.index) - 0.5),
        )
        apply_common_legend_style(fig, ax, ncols=min(len(READOUT_ORDER), 3))
        finalize_figure(fig)

        slug = dataset_name.lower().replace(" ", "_")
        output_path = outdir / f"{prefix}_{slug}.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        output_paths.append(output_path)
        if "ipykernel" in sys.modules:
            from IPython.display import display

            display(fig)
        plt.close(fig)

    return results, output_paths


# Classical and quantum reservoir comparison plots
COMPARISON_FIGURE_FACE = "#FFFFFF"
READOUT_MARKERS = {
    "Ridge Classifier": "o",
    "Random Forest": "s",
    "SVM": "^",
}

EXPECTED_SIZES = {
    "classical": {100, 300, 500},
    "quantum": {2, 3, 4, 5},
}


def make_comparison_pairs(
    results,
    *,
    aggregation="best",
    require_full_design=True,
):
    """Return one same-dataset/same-readout CR-vs-QR comparison.

    ``aggregation="best"`` uses the best observed score across reservoir
    sizes; equal scores select the smaller size deterministically.
    ``aggregation="mean"`` uses the arithmetic mean across all tested sizes.

    ``cr_min`` and ``qr_min`` describe the minimum of the best score at each
    tested size. They are configuration ranges, not confidence intervals.
    """
    if aggregation not in {"best", "mean"}:
        raise ValueError("aggregation must be either 'best' or 'mean'.")

    required = {"dataset", "readout", "source_type", "model_order", "score"}
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"Missing dataframe columns: {sorted(missing)}")

    df = results.loc[results.source_type.isin(["classical", "quantum"])].copy()
    df["dataset"] = df.dataset.replace(
        {"MIT": "MIT-BIH", "MIT Sub (Normal)": "MIT-SUB"}
    )

    if df.empty:
        raise ValueError("No reservoir results found.")
    if df[["dataset", "readout", "source_type"]].isna().any().any():
        raise ValueError("Dataset/readout/source_type labels must not be missing.")

    unknown = set(df.readout) - set(READOUT_ORDER)
    if unknown:
        raise ValueError(
            f"Unexpected readout labels: {sorted(unknown)}. Use trend_results_df."
        )

    for col in ["score", "model_order"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col]).all():
            raise ValueError(f"{col} includes missing/non-finite values.")

    if not df.score.between(0, 1).all():
        raise ValueError("Expected F1-scores in [0, 1].")

    df["size"] = np.where(
        df.source_type.eq("quantum"),
        df.model_order - 1000,
        df.model_order,
    )
    if not ((df["size"] > 0) & (df["size"] == np.floor(df["size"]))).all():
        raise ValueError("Invalid reservoir size encoded in model_order.")
    df["size"] = df["size"].astype(int)

    if df.duplicated(["dataset", "readout", "source_type", "size"]).any():
        raise ValueError(
            "Expected one score per architecture. "
            "Pass trend_results_df, not raw trials."
        )

    if require_full_design:
        expected = {(d, r) for d in DATASET_ORDER for r in READOUT_ORDER}
        actual = set(
            map(
                tuple,
                df[["dataset", "readout"]].drop_duplicates().to_numpy(),
            )
        )
        if actual != expected:
            raise ValueError(
                "Design mismatch. "
                f"Missing: {sorted(expected - actual)}; "
                f"extra: {sorted(actual - expected)}"
            )

    records = []
    for (dataset, readout), group in df.groupby(["dataset", "readout"], sort=False):
        row = {"dataset": dataset, "readout": readout}

        variants = (
            group.source_variant.dropna().unique() if "source_variant" in group else []
        )
        if len(variants) > 1:
            raise ValueError(
                f"Mixed source variants within {dataset}/{readout}: {variants}"
            )
        if len(variants):
            row["source_variant"] = variants[0]

        for family, prefix in [
            ("classical", "cr"),
            ("quantum", "qr"),
        ]:
            sub = group.loc[group.source_type.eq(family)]
            if sub.empty:
                raise ValueError(f"Missing {family} results for {dataset}/{readout}.")

            sizes = set(sub["size"])
            if require_full_design and sizes != EXPECTED_SIZES[family]:
                raise ValueError(
                    f"{dataset}/{readout}/{family}: expected "
                    f"{sorted(EXPECTED_SIZES[family])}, "
                    f"got {sorted(sizes)}"
                )

            if aggregation == "best":
                best = sub.sort_values(
                    ["score", "size"],
                    ascending=[False, True],
                ).iloc[0]
                row[f"{prefix}_f1"] = float(best.score)
                row[f"{prefix}_size"] = int(best["size"])
            else:
                row[f"{prefix}_f1"] = float(sub.score.mean())
            row[f"{prefix}_min"] = float(sub.score.min())
            row[f"{prefix}_max"] = float(sub.score.max())
            row[f"{prefix}_sizes"] = ", ".join(map(str, sorted(sizes)))

        row["qr_minus_cr"] = row["qr_f1"] - row["cr_f1"]
        row["aggregation"] = aggregation
        records.append(row)

    return pd.DataFrame(records)


def _apply_panel_style(ax):
    """Apply the same restrained axes style used in the other thesis plots."""
    ax.set_facecolor(AX_FACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.grid(
        axis="both",
        alpha=0.2,
        color=GRID_COLOR,
        linewidth=0.9,
        zorder=0,
    )
    ax.tick_params(colors="#333333")


def plot_quantum_classical_comparison(
    results,
    *,
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="quantum_classical_comparison",
    metric_label="F1-Score",
    aggregation="best",
    show_size_ranges=False,
    require_full_design=True,
    show=True,
):
    """Plot three parity panels using the results_v4 visual style.

    Each point is a same-dataset, same-readout comparison. ``aggregation``
    controls whether it shows the best score or the arithmetic mean across
    the tested reservoir sizes for each model family.

    ``show_size_ranges=True`` adds horizontal/vertical segments spanning the
    best observed score at each tested reservoir size. These are
    configuration ranges, not confidence intervals.

    Returns
    -------
    comparison_pairs : pandas.DataFrame
    paths : dict[str, pathlib.Path]
        PNG and SVG output paths.
    """
    pairs = make_comparison_pairs(
        results,
        aggregation=aggregation,
        require_full_design=require_full_design,
    )

    datasets = [d for d in DATASET_ORDER if d in set(pairs.dataset)]
    datasets += sorted(set(pairs.dataset) - set(datasets))
    readouts = [r for r in READOUT_ORDER if r in set(pairs.readout)]

    cr_sizes = sorted({int(x) for text in pairs.cr_sizes for x in text.split(", ")})
    qr_sizes = sorted({int(x) for text in pairs.qr_sizes for x in text.split(", ")})
    cr_label = (
        f"{cr_sizes[0]}–{cr_sizes[-1]}" if len(cr_sizes) > 1 else str(cr_sizes[0])
    )
    qr_label = (
        f"{qr_sizes[0]}–{qr_sizes[-1]}" if len(qr_sizes) > 1 else str(qr_sizes[0])
    )

    values = pairs[["cr_f1", "qr_f1"]].to_numpy().ravel()
    if show_size_ranges:
        values = np.r_[
            values,
            pairs[["cr_min", "cr_max", "qr_min", "qr_max"]].to_numpy().ravel(),
        ]

    lo = max(0, np.floor((values.min() - 0.055) * 10) / 10)
    hi = min(1, np.ceil((values.max() + 0.055) * 10) / 10)
    if hi - lo < 0.2:
        lo = max(0, lo - 0.1)
        hi = min(1, hi + 0.1)

    fig, axes = plt.subplots(
        1,
        len(readouts),
        figsize=(16.8, 6.8),
        squeeze=False,
        facecolor=COMPARISON_FIGURE_FACE,
        gridspec_kw={"wspace": 0.18},
    )
    fig.patch.set_facecolor(COMPARISON_FIGURE_FACE)

    for ax, readout in zip(axes[0], readouts):
        _apply_panel_style(ax)

        ax.plot(
            [lo, hi],
            [lo, hi],
            linestyle="--",
            color=SPINE_COLOR,
            linewidth=1.1,
            alpha=0.75,
            zorder=1,
        )

        for row in pairs.loc[pairs.readout.eq(readout)].itertuples():
            color = DATASET_COLORS.get(row.dataset, "#999999")

            if show_size_ranges:
                ax.hlines(
                    row.qr_f1,
                    row.cr_min,
                    row.cr_max,
                    color=color,
                    alpha=0.45,
                    linewidth=1.5,
                    zorder=2,
                )
                ax.vlines(
                    row.cr_f1,
                    row.qr_min,
                    row.qr_max,
                    color=color,
                    alpha=0.45,
                    linewidth=1.5,
                    zorder=2,
                )

            ax.scatter(
                row.cr_f1,
                row.qr_f1,
                s=105,
                color=color,
                edgecolor="white",
                linewidth=1.0,
                zorder=3,
            )

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(readout, fontsize=12, pad=10)
        ax.set_xlabel(
            f"Classical ({cr_label} nodes) · {metric_label}",
            fontsize=11,
            labelpad=9,
        )

        ax.text(
            0.035,
            0.955,
            "Quantum higher",
            transform=ax.transAxes,
            va="top",
            fontsize=9.5,
            color="#4F4F4F",
        )
        ax.text(
            0.97,
            0.035,
            "Classical higher",
            transform=ax.transAxes,
            ha="right",
            fontsize=9.5,
            color="#4F4F4F",
        )

    axes[0, 0].set_ylabel(
        f"Quantum ({qr_label} qubits) · {metric_label}",
        fontsize=11,
        labelpad=10,
    )

    title = "Classical vs. Quantum Predictive Performance"
    if aggregation == "mean":
        title = "Classical vs. Quantum Average Predictive Performance"
    fig.suptitle(
        title,
        fontsize=15,
        y=0.985,
    )

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor=DATASET_COLORS.get(d, "#999999"),
            markeredgecolor="white",
            markeredgewidth=1.0,
            markersize=8,
            label=d,
        )
        for d in datasets
    ]
    handles.append(
        Line2D(
            [],
            [],
            linestyle="--",
            color=SPINE_COLOR,
            linewidth=1.1,
            alpha=0.75,
            label="Equal F1-Score",
        )
    )

    fig.legend(
        handles=handles,
        frameon=True,
        fancybox=True,
        framealpha=0.95,
        edgecolor=LEGEND_EDGE,
        ncols=min(len(handles), 6),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.944),
    )

    if show_size_ranges:
        fig.text(
            0.5,
            0.055,
            "Segments show the range across tested reservoir sizes; "
            "they are not confidence intervals.",
            ha="center",
            fontsize=9.5,
            color="#4F4F4F",
        )
        bottom = 0.15
    else:
        bottom = 0.12

    fig.subplots_adjust(
        left=0.065,
        right=0.985,
        bottom=bottom,
        top=0.81,
        wspace=0.18,
    )

    directory = Path(outdir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {ext: directory / f"{prefix}.{ext}" for ext in ["png", "svg"]}

    fig.savefig(
        paths["png"],
        dpi=300,
        bbox_inches="tight",
        facecolor=COMPARISON_FIGURE_FACE,
    )
    fig.savefig(
        paths["svg"],
        bbox_inches="tight",
        facecolor=COMPARISON_FIGURE_FACE,
    )

    if show:
        plt.show()
    plt.close(fig)

    return pairs, paths


def plot_quantum_classical_combined_average(
    results,
    *,
    outdir="classification/thesis_combined_results_plots/results_v4",
    prefix="quantum_classical_average_combined",
    require_full_design=True,
    equal_axis_scale=False,
    legend_layout="stacked",
    dpi=300,
    show=True,
):
    """Plot all average CR-vs-QR comparisons in one parity panel.

    Dataset identity is encoded by colour and readout/classifier identity by
    marker shape. Each coordinate is the arithmetic mean across all tested
    reservoir sizes for that dataset/readout/model-family combination.
    ``equal_axis_scale=True`` gives equal data intervals identical pixel
    lengths on both axes. ``legend_layout="dataset_right"`` moves the dataset
    legend to a vertical column on the right.

    Returns
    -------
    comparison_pairs : pandas.DataFrame
    paths : dict[str, pathlib.Path]
        PNG and SVG output paths.
    """
    if legend_layout not in {"stacked", "dataset_right"}:
        raise ValueError("legend_layout must be 'stacked' or 'dataset_right'.")

    pairs = make_comparison_pairs(
        results,
        aggregation="mean",
        require_full_design=require_full_design,
    )

    datasets = [d for d in DATASET_ORDER if d in set(pairs.dataset)]
    datasets += sorted(set(pairs.dataset) - set(datasets))
    readouts = [r for r in READOUT_ORDER if r in set(pairs.readout)]

    cr_sizes = sorted({int(x) for text in pairs.cr_sizes for x in text.split(", ")})
    qr_sizes = sorted({int(x) for text in pairs.qr_sizes for x in text.split(", ")})
    cr_label = (
        f"{cr_sizes[0]}–{cr_sizes[-1]}" if len(cr_sizes) > 1 else str(cr_sizes[0])
    )
    qr_label = (
        f"{qr_sizes[0]}–{qr_sizes[-1]}" if len(qr_sizes) > 1 else str(qr_sizes[0])
    )

    values = pairs[["cr_f1", "qr_f1"]].to_numpy().ravel()
    lo = max(0, np.floor((values.min() - 0.055) * 10) / 10)
    hi = min(1, np.ceil((values.max() + 0.055) * 10) / 10)
    if hi - lo < 0.2:
        lo = max(0, lo - 0.1)
        hi = min(1, hi + 0.1)

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=COMPARISON_FIGURE_FACE)
    fig.patch.set_facecolor(COMPARISON_FIGURE_FACE)
    _apply_panel_style(ax)

    ax.plot(
        [lo, hi],
        [lo, hi],
        linestyle="--",
        color=SPINE_COLOR,
        linewidth=1.1,
        alpha=0.75,
        zorder=1,
    )

    for row in pairs.itertuples():
        ax.scatter(
            row.cr_f1,
            row.qr_f1,
            s=115,
            marker=READOUT_MARKERS[row.readout],
            color=DATASET_COLORS.get(row.dataset, "#999999"),
            edgecolor="white",
            linewidth=1.0,
            zorder=3,
        )

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    if equal_axis_scale:
        ax.set_aspect("equal", adjustable="box")
    else:
        ax.set_aspect("auto")
    ax.set_xlabel(
        f"Classical ({cr_label} nodes) · Mean F1-Score",
        fontsize=11,
        labelpad=9,
    )
    ax.set_ylabel(
        f"Quantum ({qr_label} qubits) · Mean F1-Score",
        fontsize=11,
        labelpad=10,
    )
    ax.text(
        0.035,
        0.955,
        "Quantum higher",
        transform=ax.transAxes,
        va="top",
        fontsize=9.5,
        color="#4F4F4F",
    )
    ax.text(
        0.97,
        0.035,
        "Classical higher",
        transform=ax.transAxes,
        ha="right",
        fontsize=9.5,
        color="#4F4F4F",
    )

    fig.suptitle(
        "Classical vs. Quantum Average Predictive Performance",
        fontsize=15,
        y=0.985,
    )

    dataset_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor=DATASET_COLORS.get(dataset, "#999999"),
            markeredgecolor="white",
            markeredgewidth=1.0,
            markersize=8,
            label=dataset,
        )
        for dataset in datasets
    ]
    readout_handles = [
        Line2D(
            [],
            [],
            marker=READOUT_MARKERS[readout],
            linestyle="",
            markerfacecolor="#6F6F6F",
            markeredgecolor="white",
            markeredgewidth=1.0,
            markersize=8,
            label=readout,
        )
        for readout in readouts
    ]
    readout_handles.append(
        Line2D(
            [],
            [],
            linestyle="--",
            color=SPINE_COLOR,
            linewidth=1.1,
            alpha=0.75,
            label="Equal F1-Score",
        )
    )

    legend_style = {
        "frameon": True,
        "fancybox": True,
        "framealpha": 0.95,
        "edgecolor": LEGEND_EDGE,
    }
    if legend_layout == "dataset_right":
        fig.legend(
            handles=readout_handles,
            ncols=len(readout_handles),
            loc="upper center",
            bbox_to_anchor=(0.43, 0.91),
            title="Classifier",
            **legend_style,
        )
        fig.legend(
            handles=dataset_handles,
            ncols=1,
            loc="center right",
            bbox_to_anchor=(0.82, 0.48),
            title="Dataset",
            **legend_style,
        )
        fig.subplots_adjust(left=0.08, right=0.78, bottom=0.11, top=0.79)
    else:
        fig.legend(
            handles=dataset_handles,
            ncols=len(dataset_handles),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            title="Dataset",
            **legend_style,
        )
        fig.legend(
            handles=readout_handles,
            ncols=len(readout_handles),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.865),
            title="Classifier",
            **legend_style,
        )
        fig.subplots_adjust(left=0.12, right=0.97, bottom=0.1, top=0.76)

    directory = Path(outdir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {ext: directory / f"{prefix}.{ext}" for ext in ["png", "svg"]}
    fig.savefig(
        paths["png"],
        dpi=dpi,
        facecolor=COMPARISON_FIGURE_FACE,
    )
    fig.savefig(
        paths["svg"],
        facecolor=COMPARISON_FIGURE_FACE,
    )

    if show:
        plt.show()
    plt.close(fig)

    return pairs, paths
