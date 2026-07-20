"""
model.py
--------
Architecture:
- Input projection layer
- Three residual blocks (skip connections + ReLU)
- Linear output head
"""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """A single fully-connected residual block: Linear → BN → ReLU."""

    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.block(x))


class MLP(nn.Module):
    """
    Multi-layer perceptron with residual connections.

    Args:
        input_dim:   Number of input features.
        num_classes: Number of output classes.
        hidden_dim:  Width of all hidden layers (default: 256).
    """

    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 256):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )

        self.residual_layers = nn.Sequential(
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
        )

        self.output_head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.residual_layers(x)
        return self.output_head(x)
