"""Classification reports and confusion matrices for held-out predictions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

THREE_CLASSES = ("Class 0", "Class 1", "Class 2")
TWO_CLASSES = ("Class 0", "Class 1")


def report_per_class_metrics(y_true, y_pred, path, *, class_names=THREE_CLASSES):
    """Write a named report with accuracy in the F1 column and total support."""
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, digits=4
    )
    frame = pd.DataFrame(report).transpose()
    frame.loc["accuracy", "precision"] = np.nan
    frame.loc["accuracy", "recall"] = np.nan
    frame.loc["accuracy", "f1-score"] = report["accuracy"]
    frame.loc["accuracy", "support"] = len(y_true)
    frame.to_csv(path, index=True)


def save_binary_reports(y_true, y_pred, output_dir: Path, label: str):
    """Keep both labels and the raw sklearn accuracy row for F1-selected ECG200."""
    report = classification_report(
        y_true, y_pred, labels=[0, 1], output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(output_dir / f"{label}_report.csv")
    plot_confusion_matrix(
        y_true,
        y_pred,
        None,
        output_dir / f"{label}_confusion_matrix.png",
        class_names=TWO_CLASSES,
        compact=True,
    )


def plot_confusion_matrix(
    y_true, y_pred, title, path, *, class_names=THREE_CLASSES, compact=False, close=True
):
    """The compact binary layout includes missing labels and skips display."""
    labels = [0, 1] if compact else None
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    # Historical full-size plots use lowercase for the first vertical tick.
    y_ticks = class_names if compact else (class_names[0].lower(), *class_names[1:])
    fig = plt.figure(figsize=(5, 4) if compact else (7, 6))
    try:
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=y_ticks,
        )
        if title is not None:
            plt.title(title)
        plt.xlabel("Predicted" if compact else "Predicted label")
        plt.ylabel("True" if compact else "True label")
        plt.tight_layout()
        fig.savefig(path, dpi=300)
        if not compact:
            plt.show()
    finally:
        if close:
            plt.close(fig)


def save_classification_reports(
    y_true, y_pred, output_dir: Path, *, model, suffix, title, class_names=THREE_CLASSES
):
    """Save both full-size legacy reports using the dataset's filename suffix."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        y_true,
        y_pred,
        title,
        output_dir / f"{model}_confusion_matrix_{suffix}.png",
        class_names=class_names,
        close=False,
    )
    report_per_class_metrics(
        y_true,
        y_pred,
        output_dir / f"{model}_classification_report_{suffix}.csv",
        class_names=class_names,
    )
