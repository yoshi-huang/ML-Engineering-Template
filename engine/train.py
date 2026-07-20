"""
train.py
--------
Training loop for a single fold, including per-epoch logging,
TensorBoard writing, and final evaluation.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.rich import trange

from engine.evaluate import evaluate, sensitivity_analysis


def train(
    model: nn.Module,
    dataloader: tuple[DataLoader, DataLoader, DataLoader],
    epochs: int,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module = None,
    device: str = "cpu",
    logger=None,
    writer: SummaryWriter = None,
) -> tuple[float, float, float, list[float]]:
    """
    Run the training loop for one fold.

    Args:
        model:      Model to train.
        dataloader: Tuple of (train_loader, val_loader, test_loader).
        epochs:     Number of training epochs.
        optimizer:  Optimizer instance.
        loss_fn:    Loss function; defaults to CrossEntropyLoss.
        device:     Device to run on.
        logger:     Logger for debug/info output.
        writer:     TensorBoard SummaryWriter (optional).

    Returns:
        (test_loss, test_acc, baseline_acc, feature_importance)
    """
    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()

    train_loader, val_loader, test_loader = dataloader

    for epoch in trange(epochs):
        model.train()
        epoch_train_loss = 0.0

        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)

            preds = model(X)
            loss = loss_fn(preds, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_train_loss += loss.item()

        epoch_train_loss /= len(train_loader)

        # ── Validation ───────────────────────────────────────────────────────
        epoch_val_loss, epoch_val_acc = evaluate(model, val_loader, loss_fn, device)

        # ── TensorBoard scalars ──────────────────────────────────────────────
        if writer:
            writer.add_scalar("Loss/train", epoch_train_loss, epoch + 1)
            writer.add_scalar("Loss/val", epoch_val_loss, epoch + 1)
            writer.add_scalar("Acc/val", epoch_val_acc, epoch + 1)

        if logger:
            logger.debug("Epoch %d | Train Loss: %.4f", epoch + 1, epoch_train_loss)
            logger.debug(
                "Epoch %d | Val Loss: %.4f | Val Acc: %.4f",
                epoch + 1, epoch_val_loss, epoch_val_acc,
            )

    # ── Final test evaluation ────────────────────────────────────────────────
    test_loss, test_acc = evaluate(model, test_loader, loss_fn, device)
    baseline_acc, importance = sensitivity_analysis(model, test_loader, device)

    # Log the computation graph using one test batch
    if writer:
        sample_batch = next(iter(test_loader))
        writer.add_graph(model, sample_batch[0].to(device))
        writer.close()

    if logger:
        logger.info(
            "TEST | Loss: %.4f | Acc: %.4f",
            test_loss, test_acc,
        )

    return test_loss, test_acc, baseline_acc, importance
