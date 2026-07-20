"""
model_utils.py
--------------
Utility functions for model inspection and experiment logging.
"""

import logging
from pprint import pformat

import torch.nn as nn
from torch.utils.data import DataLoader


def count_parameters(model: nn.Module) -> int:
    """Return total number of parameters in a model."""
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: nn.Module) -> int:
    """Return number of parameters that require gradients."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def log_experiment_info(
    logger: logging.Logger,
    exp_name: str,
    fold: int,
    cfg: dict,
    device,
    model: nn.Module,
    optimizer,
    loss_fn: nn.Module,
    dataloader: tuple[DataLoader, DataLoader, DataLoader],
    categorical_cols: list[str],
) -> None:
    """
    Log a structured summary of the current experiment configuration.

    Args:
        logger:          Logger instance.
        exp_name:        Experiment identifier string.
        fold:            Zero-based fold index.
        cfg:             Full config dict.
        device:          Torch device.
        model:           Model instance.
        optimizer:       Optimizer instance.
        loss_fn:         Loss function instance.
        dataloader:      Tuple of (train, val, test) DataLoaders.
        categorical_cols: Categorical column names used in preprocessing.
    """
    train_loader, val_loader, test_loader = dataloader

    logger.info(
        """
    Experiment : %s
    Fold       : %d
    Device     : %s
    Config     :
%s
    Categorical columns : %s
    Dataset sizes | train: %d | valid: %d | test: %d
    DataLoader    | batch_size: %d | train_shuffle: True | valid/test_shuffle: False
    Model         : %s
    Parameters    | total: %d | trainable: %d
    Loss function : %s
    Optimizer     : %s
    Optimizer cfg :
%s
        """,
        exp_name,
        fold + 1,
        device,
        pformat(cfg, sort_dicts=False),
        categorical_cols,
        len(train_loader.dataset),
        len(val_loader.dataset),
        len(test_loader.dataset),
        train_loader.batch_size,
        model,
        count_parameters(model),
        count_trainable_parameters(model),
        loss_fn.__class__.__name__,
        optimizer.__class__.__name__,
        pformat(optimizer.defaults, sort_dicts=False),
    )
