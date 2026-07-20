"""
preprocess.py
-------------
Preprocessing pipeline for inference (no labels).

Responsibilities:
- Load saved training artifacts (feature names, median values)
- Replicate the training feature space for unseen test data
- Return a label-free CSVDataset ready for DataLoader
"""

import json

import pandas as pd
import torch
from torch.utils.data import Dataset

from data.dataset import CSVDataset


def build_infer_dataset(
    dataset_path: str,
    categorical_cols: list[str] = [],
    feature_cols: list[str] = [],
    artifacts_dir: str = "artifacts",
) -> CSVDataset:
    """
    Load a CSV file and transform it into a CSVDataset aligned with the
    training feature space saved during training.

    Args:
        dataset_path:    Path to the inference CSV file.
        categorical_cols: Columns that were one-hot encoded during training.
        feature_cols:    Columns used as features during training.
        artifacts_dir:   Directory containing feature_names.json and
                         median_values.json saved from training.

    Returns:
        A CSVDataset with dummy labels (zeros) for use in DataLoader.
    """
    df = pd.read_csv(dataset_path)

    # Load training artifacts to replicate exact feature space
    with open(f"{artifacts_dir}/feature_names.json", "r") as f:
        feature_names: list[str] = json.load(f)

    median_values = pd.read_json(f"{artifacts_dir}/median_values.json", typ="series")

    if not feature_cols:
        # Simple mode: encode all categoricals and reindex to training columns
        df_encoded = pd.get_dummies(df, columns=categorical_cols)
        X = df_encoded.reindex(columns=feature_names, fill_value=0).astype("float32").values

    else:
        x_onehot = [col for col in categorical_cols if col in feature_cols]

        # Add missing-indicator flags before imputing
        missing_flags = df[feature_cols].isna().astype(int)
        missing_flags.columns = [f"{col}_missing" for col in feature_cols]

        # Impute with training medians to avoid data leakage
        X_filled = df[feature_cols].fillna(median_values)
        X_tagged = pd.concat([X_filled, missing_flags], axis=1)

        X_encoded = pd.get_dummies(X_tagged, columns=x_onehot)

        # Align to the exact column order seen during training
        X = X_encoded.reindex(columns=feature_names, fill_value=0).astype("float32").values

    # Provide dummy labels so this dataset is compatible with DataLoader loops
    y_dummy = torch.zeros(len(X))

    return CSVDataset(X, y_dummy.numpy(), feature_names)
