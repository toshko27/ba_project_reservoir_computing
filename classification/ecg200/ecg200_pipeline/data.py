import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ecg200_pipeline.paths import DATASET_DIR, SOURCE_ARCHIVE


def extract_ecg200(zip_path=SOURCE_ARCHIVE, out_dir=DATASET_DIR):
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)

    def load_ucr_txt(path):
        data = np.loadtxt(path)
        y = data[:, 0].astype(int)
        X = data[:, 1:].astype(np.float32)
        return X, y

    X_train, y_train = load_ucr_txt(out_dir / "ECG200_TRAIN.txt")
    X_test, y_test = load_ucr_txt(out_dir / "ECG200_TEST.txt")

    y_train_01 = (y_train == 1).astype(np.int64)
    y_test_01 = (y_test == 1).astype(np.int64)

    np.savez_compressed(
        out_dir / "ECG200_extracted.npz",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        y_train_01=y_train_01,
        y_test_01=y_test_01,
    )

    columns = ["label"] + [f"t{i}" for i in range(X_train.shape[1])]
    pd.DataFrame(np.column_stack([y_train, X_train]), columns=columns).to_csv(
        out_dir / "ECG200_train.csv", index=False
    )
    pd.DataFrame(np.column_stack([y_test, X_test]), columns=columns).to_csv(
        out_dir / "ECG200_test.csv", index=False
    )

    print("X_train:", X_train.shape, "y_train:", y_train.shape)
    print("X_test :", X_test.shape, "y_test :", y_test.shape)
    print("Original labels:", sorted(np.unique(np.concatenate([y_train, y_test]))))
    print("Saved to:", out_dir)

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    extract_ecg200()
