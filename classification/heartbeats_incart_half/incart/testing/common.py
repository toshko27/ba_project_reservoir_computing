"""Metrics and reports shared by INCART evaluations."""

from pathlib import Path

from bioqrc import reporting
from bioqrc.evaluation import metric_tuple

compute_metrics = metric_tuple


def get_dir_and_title_string(name):
    name_l = str(name).lower()
    if "svm" in name_l:
        return "svm", "SVM"
    if "linear" in name_l:
        return "linear", "Linear"
    if "forest" in name_l or "rf" in name_l:
        return "rf", "Random Forest"
    return None


def plot_confusion_matrix(y_true, y_pred, readout_title: str, cm_plot_path: Path):
    reporting.plot_confusion_matrix(
        y_true, y_pred, readout_title, cm_plot_path, close=False
    )


def report_per_class_metrics(y_true, y_pred, report_csv_path: Path):
    reporting.report_per_class_metrics(y_true, y_pred, report_csv_path)
