import numpy as np

from bioqrc.utils import ridge_closed_form

# Test ridge regression closed form solution with normal data.


def test_ridge_simple_linear_data():
    """Test ridge closed form with simple linear relationship."""
    np.random.seed(42)
    n_samples = 20
    n_features = 3
    X = np.random.randn(n_samples, n_features)
    true_weights = np.array([2.0, -1.5, 0.8])
    Y = X @ true_weights + np.random.randn(n_samples) * 0.1

    W = ridge_closed_form(X, Y, beta=0.01)

    predictions = X @ W
    mse = np.mean((Y - predictions) ** 2)
    assert mse < 0.5, "MSE should be small for this linear problem"
    assert W.shape == (n_features,)


def test_ridge_regularization_effect():
    """Test that regularization parameter affects solution."""
    np.random.seed(123)
    X = np.random.randn(15, 4)
    Y = np.random.randn(15, 1)

    W_no_reg = ridge_closed_form(X, Y, beta=0.0)
    W_with_reg = ridge_closed_form(X, Y, beta=1.0)

    assert W_no_reg.shape == W_with_reg.shape
    assert not np.allclose(W_no_reg, W_with_reg), "Regul. should change solution"
    assert np.linalg.norm(W_with_reg) <= np.linalg.norm(W_no_reg), (
        "Reg. should reduce magnitude"
    )


# Test ridge regression closed form with edge cases.


def test_ridge_single_sample():
    """Test ridge closed form with minimal single sample."""
    X = np.array([[1.0, 2.0, 3.0]])
    Y = np.array([6.0])
    alpha = 0.1

    W = ridge_closed_form(X, Y, beta=alpha)

    assert W.shape == (3,)
    prediction = X @ W
    assert np.isfinite(prediction).all(), "Result should be finite"


def test_ridge_high_regularization():
    """Test ridge closed form with very high regularization."""
    np.random.seed(99)
    X = np.random.randn(10, 5)
    Y = np.random.randn(10, 1)

    W = ridge_closed_form(X, Y, beta=1000.0)

    assert np.isfinite(W).all(), "Weights should be finite"
    assert np.linalg.norm(W) < 1.0, "High regshould heavily shrink weights toward zero"
