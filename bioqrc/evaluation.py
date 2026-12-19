"""Classification scores for experiment test sets."""

from bioqrc.metrics import get_accuracy, get_f1_score, get_precision, get_recall


def test_scores(y_true, y_pred):
    """Keep the original metric types and result column order."""
    return {
        "test_accuracy": get_accuracy(y_true, y_pred),
        "test_recall": get_recall(y_true, y_pred),
        "test_precision": get_precision(y_true, y_pred),
        "test_f1": get_f1_score(y_true, y_pred),
    }


def compute_metrics(y_true, y_pred):
    """Print scores in the Bonn, INCART and legacy ECG200 display order."""
    metrics = test_scores(y_true, y_pred)
    for label, key in (
        ("Accuracy", "test_accuracy"),
        ("Precision", "test_precision"),
        ("Recall", "test_recall"),
        ("F1 Score", "test_f1"),
    ):
        print(f"{label}: {metrics[key]:.4f}")
    return metrics


def metric_tuple(y_true, y_pred):
    """Preserve the positional API used in INCART and legacy ECG200."""
    scores = compute_metrics(y_true, y_pred)
    return (
        scores["test_accuracy"],
        scores["test_recall"],
        scores["test_precision"],
        scores["test_f1"],
    )
