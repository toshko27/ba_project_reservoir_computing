import pickle
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from bioqrc.utils import balanced_dataset, ridge_closed_form

font = {"family": "serif", "serif": "helvet", "weight": "bold", "size": 15}

matplotlib.rc("font", **font)
matplotlib.rc("text", usetex=True)

plt.figure(figsize=(10, 6))
for idx, vnode in enumerate([1, 2, 3]):
    test_path = Path(f"dataset/test_set2_vnode_{vnode}.pkl")
    train_path = Path(f"dataset/train_set2_vnode_{vnode}.pkl")
    if not test_path.exists() or not train_path.exists():
        raise FileNotFoundError(
            f"Test or train file for vnode {vnode} not found. Please check the dataset directory."
        )

    with test_path.open("rb") as handle:
        data_test = pickle.load(handle)
    with train_path.open("rb") as handle:
        data_train = pickle.load(handle)
    labels_test = data_test["labels"]
    measurments_test = data_test["measurements"]
    labels_train = data_train["labels"]
    measurments_train = data_train["measurements"]
    X_train, y_train = balanced_dataset(labels_train, measurments_train)
    X_test, y_test = balanced_dataset(labels_test, measurments_test)

    betas = [
        1e-9,
        1e-8,
        1e-7,
        1e-6,
        1e-5,
        1e-4,
        1e-3,
        1e-2,
        1e-1,
        1,
        2,
        3,
        4,
        5,
        10,
        100,
    ]
    accuracies = []
    for beta in betas:
        W = ridge_closed_form(X_train, y_train, beta=beta)
        y_pred = X_test @ W
        y_pred = np.where(y_pred < 0, -1, 1)
        same_count = np.sum(y_pred == y_test)
        accuracy = same_count / y_test.shape[0] * 100
        accuracies.append(accuracy)

    plt.plot(betas, accuracies, marker="o", label=f"$V$ = {vnode}")
plt.xscale("log")
plt.xlabel(r"Regularization parameter $\beta$")
plt.ylabel(r"Accuracy \%")
plt.title(r"Accuracy vs Regularization Parameter $\beta$ for different V")
plt.grid()
plt.legend()
plt.show()
