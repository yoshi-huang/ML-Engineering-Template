"""
evaluate.py
-----------
Evaluation utilities: loss/accuracy computation and permutation importance.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module = None,
    device: str = "cpu",
) -> tuple[float, float]:
    """
    Compute average loss and accuracy over a dataloader.

    Args:
        model:      Model in eval mode (set internally).
        dataloader: DataLoader yielding (X, y) batches.
        loss_fn:    Loss function; defaults to CrossEntropyLoss.
        device:     Device to run inference on.

    Returns:
        (avg_loss, accuracy) as floats.
    """
    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            # Support one-hot labels
            if y.ndim > 1:
                y = torch.argmax(y, dim=1)

            preds = model(X)
            total_loss += loss_fn(preds, y).item()

            predicted = preds.argmax(dim=1)
            total_correct += (predicted == y).sum().item()
            total_samples += y.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = total_correct / total_samples

    return avg_loss, accuracy


def sensitivity_analysis(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cpu",
) -> tuple[float, list[float]]:
    """
    Estimate feature importance via permutation: shuffle each feature column
    and measure the resulting drop in accuracy.

    Args:
        model:      Trained model.
        dataloader: DataLoader for the evaluation set.
        device:     Device to run inference on.

    Returns:
        (baseline_acc, importance) where importance[i] is the accuracy
        drop when feature i is permuted.
    """
    model.eval()
    num_features = dataloader.dataset.X.shape[1]

    # ── Baseline accuracy ────────────────────────────────────────────────────
    baseline_correct = 0
    baseline_total = 0

    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            if y.ndim > 1:
                y = torch.argmax(y, dim=1)

            baseline_correct += (model(X).argmax(dim=1) == y).sum().item()
            baseline_total += y.size(0)

    baseline_acc = baseline_correct / baseline_total

    # ── Permutation importance ───────────────────────────────────────────────
    importance = []

    for feature_idx in range(num_features):
        correct = 0
        total = 0

        with torch.no_grad():
            for X, y in dataloader:
                X_perm = X.clone()

                # Shuffle the target feature column within the batch
                perm_idx = torch.randperm(X_perm.size(0))
                X_perm[:, feature_idx] = X_perm[perm_idx, feature_idx]

                X_perm = X_perm.to(device)
                y = y.to(device)

                if y.ndim > 1:
                    y = torch.argmax(y, dim=1)

                correct += (model(X_perm).argmax(dim=1) == y).sum().item()
                total += y.size(0)

        importance.append(baseline_acc - correct / total)

    return baseline_acc, importance
