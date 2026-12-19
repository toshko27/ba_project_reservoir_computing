import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from bioqrc.experiments import kfold_crossval


class MajorityReadout:
    def fit(self, X, y):
        self.label = int(np.mean(y) >= 0.5)
        return self

    def predict(self, X):
        return np.full(len(X), self.label, dtype=int)


def test_default_kfold_is_unchanged():
    X = np.arange(20).reshape(-1, 1)
    y = np.tile([0, 1], 10)

    default = kfold_crossval(MajorityReadout(), X, y, k=5)
    explicit = kfold_crossval(
        MajorityReadout(), X, y, splitter=KFold(n_splits=5, shuffle=False)
    )

    for default_scores, explicit_scores in zip(default, explicit):
        np.testing.assert_array_equal(default_scores, explicit_scores)


def test_custom_stratified_splitter_uses_its_fold_count():
    X = np.arange(20).reshape(-1, 1)
    y = np.array([0] * 10 + [1] * 10)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = kfold_crossval(MajorityReadout(), X, y, splitter=splitter)

    assert len(scores) == 8
    assert all(result.shape == (5,) for result in scores)
