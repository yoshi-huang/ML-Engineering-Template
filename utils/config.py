"""
config.py
---------
Configuration loading and CLI argument parsing.

YAML values serve as defaults; CLI flags override them at runtime.
"""

import argparse

import yaml


def load_config(path: str) -> dict:
    """Load and return a YAML config file as a dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def parse_args(config_path: str = "configs/config.yaml") -> dict:
    """
    Parse CLI arguments and merge them into the YAML config.

    CLI flags override the corresponding YAML defaults, making it easy
    to run quick experiments without editing config files.

    Args:
        config_path: Path to the base YAML config file.

    Returns:
        Merged config dict with CLI overrides applied.
    """
    cfg = load_config(config_path)

    parser = argparse.ArgumentParser(description="Titanic MLP training")

    parser.add_argument("--batch_size",    type=int,   default=cfg["train"]["batch_size"])
    parser.add_argument("--lr",            type=float, default=cfg["train"]["lr"])
    parser.add_argument("--epochs",        type=int,   default=cfg["train"]["epochs"])
    parser.add_argument("--random_state",  type=int,   default=cfg["train"]["random_state"])
    parser.add_argument("--dataset_path",              default=cfg["data"]["path"])
    parser.add_argument("--test_size",     type=float, default=cfg["data"]["test_size"])
    parser.add_argument("--kfold",         type=int,   default=cfg["KFold"]["n_splits"])
    parser.add_argument("--hidden_dim",    type=int,   default=cfg["model"]["hidden_dim"])

    args = parser.parse_args()

    # Write CLI overrides back into the config dict
    cfg["train"]["batch_size"]   = args.batch_size
    cfg["train"]["lr"]           = args.lr
    cfg["train"]["epochs"]       = args.epochs
    cfg["train"]["random_state"] = args.random_state
    cfg["data"]["path"]          = args.dataset_path
    cfg["data"]["test_size"]     = args.test_size
    cfg["KFold"]["n_splits"]     = args.kfold
    cfg["model"]["hidden_dim"]   = args.hidden_dim

    return cfg
