"""
dataset.py
----------
Provides the dataset class and data loading utilities for training.

Responsibilities:
- Define CSVDataset (shared by training and inference)
- Preprocess raw CSV into feature/label arrays
- Save training artifacts (feature names, median values)
- Split data into train / test sets
"""

import json

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


class CSVDataset(Dataset):
    """PyTorch Dataset wrapping feature and label tensors loaded from CSV."""

    def __init__(self, X: np.ndarray, y: np.ndarray, feature_names: list[str]):
        self.feature_names = feature_names
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def build_train_dataset(
    dataset_path: str,
    logger,
    categorical_cols: list[str] = [],
    feature_cols: list[str] = [],
    label_cols: list[str] = [],
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple["CSVDataset", "CSVDataset"]:
    """
    Load a CSV file, preprocess features/labels, save training artifacts,
    and return train/test CSVDataset splits.

    Args:
        dataset_path:    Path to the CSV file.
        logger:          Logger instance for debug output.
        categorical_cols: Columns to one-hot encode.
        feature_cols:    Columns to use as features (all except last if empty).
        label_cols:      Columns to use as labels (last column if empty).
        test_size:       Fraction of data reserved for the test split.
        random_state:    Random seed for reproducibility.

    Returns:
        (train_dataset, test_dataset) as CSVDataset instances.
    """
    df = pd.read_csv(dataset_path)

    if not feature_cols and not label_cols:
        # Simple mode: one-hot encode categoricals, use all-but-last as features
        df_encoded = pd.get_dummies(df, columns=categorical_cols)
        feature_names = df_encoded.iloc[:, :-1].columns.tolist()
        X = df_encoded.iloc[:, :-1].astype("float32").values
        y = df_encoded.iloc[:, -1].astype("float32").values

    else:
        # Explicit mode: separate feature/label columns with missing-value handling
        x_onehot = list(set(categorical_cols) & set(feature_cols))
        y_onehot = list(set(categorical_cols) & set(label_cols))

        # Add binary missing-indicator flags before filling NaNs
        missing_flags = df[feature_cols].isna().astype(int)
        missing_flags.columns = [f"{col}_missing" for col in feature_cols]

        X_filled = df[feature_cols].fillna(df[feature_cols].median(numeric_only=True))
        X_tagged = pd.concat([X_filled, missing_flags], axis=1)
        X_encoded = pd.get_dummies(X_tagged, columns=x_onehot)

        feature_names = X_encoded.columns.tolist()
        X = X_encoded.astype("float32").values

        y_encoded = pd.get_dummies(df[label_cols], columns=y_onehot)
        y = y_encoded.astype("float32").values

    logger.debug("Dataset  input | dtype: %s  shape: %s", X.dtype, X.shape)
    logger.debug("Dataset output | dtype: %s  shape: %s", y.dtype, y.shape)

    # Persist artifacts so inference can align to the same feature space
    with open("artifacts/feature_names.json", "w") as f:
        json.dump(feature_names, f)

    df[feature_cols].median(numeric_only=True).to_json("artifacts/median_values.json")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True
    )

    train_dataset = CSVDataset(X_train, y_train, feature_names)
    test_dataset = CSVDataset(X_test, y_test, feature_names)

    return train_dataset, test_dataset
