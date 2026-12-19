import jax.numpy as jnp

from bioqrc.metrics import get_f1_score, get_precision, get_recall


def test_binary_classification_metrics_from_labels():
    y_true = jnp.array([0, 1, 1, 0])
    y_pred = jnp.array([0, 1, 0, 0])

    assert jnp.allclose(get_precision(y_true, y_pred), 1.0)
    assert jnp.allclose(get_recall(y_true, y_pred), 0.5)
    assert jnp.allclose(get_f1_score(y_true, y_pred), 2.0 / 3.0)


def test_binary_classification_metrics_from_probabilities():
    y_true = jnp.array([0, 1, 1, 0])
    y_pred = jnp.array([0.1, 0.8, 0.3, 0.2])

    assert jnp.allclose(get_precision(y_true, y_pred), 1.0)
    assert jnp.allclose(get_recall(y_true, y_pred), 0.5)
    assert jnp.allclose(get_f1_score(y_true, y_pred), 2.0 / 3.0)


def test_multiclass_classification_metrics_from_labels():
    y_true = jnp.array([0, 1, 2, 1])
    y_pred = jnp.array([0, 2, 2, 1])

    assert jnp.allclose(get_precision(y_true, y_pred), 5.0 / 6.0)
    assert jnp.allclose(get_recall(y_true, y_pred), 5.0 / 6.0)
    assert jnp.allclose(get_f1_score(y_true, y_pred), 7.0 / 9.0)


def test_multiclass_classification_metrics_from_logits():
    y_true = jnp.array([0, 1, 2, 1])
    y_pred = jnp.array(
        [
            [0.9, 0.1, 0.0],
            [0.1, 0.2, 0.7],
            [0.1, 0.2, 0.7],
            [0.2, 0.7, 0.1],
        ]
    )

    assert jnp.allclose(get_precision(y_true, y_pred), 5.0 / 6.0)
    assert jnp.allclose(get_recall(y_true, y_pred), 5.0 / 6.0)
    assert jnp.allclose(get_f1_score(y_true, y_pred), 7.0 / 9.0)


def test_binary_classification_metrics_handle_zero_division():
    y_true = jnp.array([0, 0, 0, 0])
    y_pred = jnp.array([0, 0, 0, 0])

    assert jnp.allclose(get_precision(y_true, y_pred), 0.0)
    assert jnp.allclose(get_recall(y_true, y_pred), 0.0)
    assert jnp.allclose(get_f1_score(y_true, y_pred), 0.0)
