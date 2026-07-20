"""
main.py
-------
Entry point for training with Stratified K-Fold cross-validation.

Flow:
  1. Parse config / CLI args
  2. Load and preprocess the dataset
  3. For each fold: build loaders → init model → train → log results
  4. Print the cross-validation summary
"""

import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from data.dataset import build_train_dataset
from engine.train import train
from models.model import MLP
from utils.config import parse_args
from utils.logger import get_logger
from utils.model_utils import log_experiment_info


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_name = f"exp_{int(time.time())}"

    logger = get_logger(log_dir=f"runs/{exp_name}")
    fold_scores: list[float] = []

    # ── Config ───────────────────────────────────────────────────────────────
    cfg = parse_args()

    batch_size = cfg["train"]["batch_size"]
    lr         = cfg["train"]["lr"]
    epochs     = cfg["train"]["epochs"]
    data_path  = cfg["data"]["path"]

    random_state     = cfg["train"]["random_state"]
    categorical_cols = cfg["data"]["categorical_cols"]
    feature_cols     = cfg["data"]["feature_cols"]
    label_cols       = cfg["data"]["label_cols"]

    skf = StratifiedKFold(
        n_splits=cfg["KFold"]["n_splits"],
        shuffle=True,
        random_state=random_state,
    )

    # ── Dataset ──────────────────────────────────────────────────────────────
    logger.info("Loading dataset from: %s", data_path)

    train_dataset, test_dataset = build_train_dataset(
        data_path,
        logger=logger,
        categorical_cols=categorical_cols,
        feature_cols=feature_cols,
        label_cols=label_cols,
        test_size=cfg["data"]["test_size"],
        random_state=random_state,
    )

    # ── K-Fold loop ──────────────────────────────────────────────────────────
    logger.info("Starting %d-fold cross-validation...", cfg["KFold"]["n_splits"])

    labels = train_dataset.y.argmax(dim=1)

    for fold, (train_idx, valid_idx) in enumerate(
        skf.split(range(len(train_dataset)), labels)
    ):
        fold_dir = f"runs/{exp_name}/fold_{fold + 1}"
        logger = get_logger(log_dir=fold_dir)
        writer = SummaryWriter(fold_dir)

        logger.info("── Fold %d ──────────────────────────────────────", fold + 1)

        # Build fold-specific DataLoaders
        train_loader = DataLoader(
            Subset(train_dataset, train_idx),
            batch_size=batch_size,
            shuffle=True,
        )
        valid_loader = DataLoader(
            Subset(train_dataset, valid_idx),
            batch_size=batch_size,
            shuffle=False,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
        )

        dataloader = (train_loader, valid_loader, test_loader)

        # Initialise model, loss, and optimizer fresh for each fold
        model = MLP(
            input_dim=cfg["model"]["input_dim"],
            num_classes=cfg["model"]["num_classes"],
            hidden_dim=cfg["model"]["hidden_dim"],
        ).to(device)

        loss_fn   = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr
        )

        log_experiment_info(
            logger, exp_name, fold, cfg, device,
            model, optimizer, loss_fn, dataloader, categorical_cols,
        )

        # ── Train ─────────────────────────────────────────────────────────
        logger.info("Training fold %d...", fold + 1)

        _, test_acc, baseline_acc, importance = train(
            model, dataloader, epochs, optimizer,
            loss_fn=loss_fn, device=device,
            logger=logger, writer=writer,
        )

        # ── Feature importance report ──────────────────────────────────────
        group_importance: dict[str, float] = defaultdict(float)
        for name, imp in zip(train_dataset.feature_names, importance):
            group_importance[name.split("_")[0]] += imp

        importance_lines = "\n".join(
            f"  {name:<20s}: {imp:+.4f}"
            for name, imp in group_importance.items()
        )
        logger.info("Permutation Importance (baseline acc=%.4f):\n%s", baseline_acc, importance_lines)

        # ── Persist model ──────────────────────────────────────────────────
        fold_scores.append(test_acc)
        torch.save(model.state_dict(), f"{fold_dir}/model.pth")

    # ── Cross-validation summary ─────────────────────────────────────────────
    fold_lines = "\n".join(
        f"  Fold {i}: {score:.4f}"
        for i, score in enumerate(fold_scores, start=1)
    )
    logger.info(
        "Cross-validation results:\n%s\n  Mean: %.4f ± %.4f",
        fold_lines,
        np.mean(fold_scores),
        np.std(fold_scores),
    )


if __name__ == "__main__":
    main()
