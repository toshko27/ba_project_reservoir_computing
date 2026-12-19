import csv

import numpy as np
import pytest

from bioqrc import evaluation, reporting


def test_metric_tuple_preserves_recall_before_precision():
    truth = np.array([0, 0, 1, 1, 1])
    predicted = np.array([0, 0, 1, 0, 0])
    assert evaluation.metric_tuple(truth, predicted) == pytest.approx(
        (0.6, 1 / 3, 1, 0.5)
    )


@pytest.mark.parametrize("names", [reporting.TWO_CLASSES, reporting.THREE_CLASSES])
def test_named_report_accuracy_row(tmp_path, names):
    path = tmp_path / "report.csv"
    labels = list(range(len(names)))
    reporting.report_per_class_metrics(labels, labels, path, class_names=names)
    with path.open() as handle:
        rows = {name: values for name, *values in csv.reader(handle)}
    assert all(name in rows for name in names)
    assert rows["accuracy"] == ["", "", "1.0", str(float(len(names)))]


def test_binary_report_keeps_missing_class(tmp_path):
    reporting.save_binary_reports([0, 0], [0, 0], tmp_path, "binary")
    with (tmp_path / "binary_report.csv").open() as handle:
        rows = {name: values for name, *values in csv.reader(handle)}
    assert list(map(float, rows["1"])) == [0] * 4
    assert (tmp_path / "binary_confusion_matrix.png").stat().st_size > 0
