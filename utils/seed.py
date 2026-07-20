"""
seed.py
-------
Global random seed setup for reproducibility across Python, NumPy, and PyTorch.
"""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """
    Set random seeds for all relevant libraries.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
