"""Train / validation / test split utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def split_data(
    y: np.ndarray,
    df: pd.DataFrame | None = None,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray | None, np.ndarray]]:
    """Return stratified folds with an inner validation split.

    A few folds make the reported metrics less dependent on a single random
    split. For each fold, the held-out fold is used as the evaluation test
    split; a small stratified part of the remaining data is used for threshold
    tuning.
    """
    y = np.asarray(y).astype(int)
    idx = np.arange(len(y))

    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    splits: list[tuple[np.ndarray, np.ndarray | None, np.ndarray]] = []
    for fold_id, (idx_train_val, idx_test) in enumerate(skf.split(idx, y)):
        y_train_val = y[idx_train_val]
        relative_val = val_size / (1.0 - test_size)

        idx_train, idx_val = train_test_split(
            idx_train_val,
            test_size=relative_val,
            random_state=random_state + fold_id,
            stratify=y_train_val,
        )
        splits.append((idx_train.astype(int), idx_val.astype(int), idx_test.astype(int)))

    return splits
