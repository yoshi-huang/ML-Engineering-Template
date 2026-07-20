"""
inference.py
------------
Run inference on the Titanic test set and write a Kaggle submission CSV.

Usage (from project root):
    python -m models.inference      # recommended
    python models/inference.py      # also works
"""

import csv
import sys
from pathlib import Path

# Ensure the project root is on sys.path when the file is run directly
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import torch
from torch.utils.data import DataLoader

from data.preprocess import build_infer_dataset
from models.model import MLP
from utils.config import load_config


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, device: torch.device) -> MLP:
    """
    Instantiate the MLP from config and load saved weights.

    Args:
        checkpoint_path: Path to the .pth checkpoint file.
        device:          Device to map the weights onto.

    Returns:
        Model in eval mode.
    """
    cfg = load_config("configs/config.yaml")

    model = MLP(
        input_dim=cfg["model"]["input_dim"],
        num_classes=cfg["model"]["num_classes"],
    ).to(device)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    return model


# ── Inference ────────────────────────────────────────────────────────────────

def predict(
    model: MLP,
    dataloader: DataLoader,
    device: torch.device,
    ) -> torch.Tensor:
    """
    Run forward passes over the dataloader and collect predictions.

    Args:
        model:      Trained model in eval mode.
        dataloader: DataLoader for the inference dataset.
        device:     Device to run inference on.

    Returns:
        1-D tensor of predicted class indices.
    """
    predictions: list[torch.Tensor] = []

    with torch.no_grad():
        for X, _ in dataloader:
            X = X.to(device)
            preds = model(X).argmax(dim=1)
            predictions.append(preds.cpu())

    return torch.cat(predictions, dim=0)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    cfg    = load_config("configs/config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    categorical_cols = cfg["data"]["categorical_cols"]
    feature_cols     = cfg["data"]["feature_cols"]

    infer_cfg  = cfg["inference"]
    data_path  = infer_cfg["data_path"]
    model_path = infer_cfg["model_path"]
    out_path   = infer_cfg["output_path"]
    batch_size = infer_cfg["batch_size"]
    taskid_offset = infer_cfg["task_id_offset"]

    # Build inference dataset aligned to training feature space
    infer_dataset = build_infer_dataset(
        data_path,
        categorical_cols=categorical_cols,
        feature_cols=feature_cols,
    )
    infer_loader = DataLoader(infer_dataset, batch_size=batch_size, shuffle=False)

    model       = load_model(model_path, device)
    predictions = predict(model, infer_loader, device)

    with open(out_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["PassengerId", "Survived"])
        for i, pred in enumerate(predictions):
            writer.writerow([taskid_offset + i, pred.item()])

    print(f"Predictions written to {out_path}  ({len(predictions)} rows)")


if __name__ == "__main__":
    main()
