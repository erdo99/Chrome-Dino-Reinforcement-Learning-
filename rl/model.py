"""DQN Q-Network: state (4) -> Q values (2)."""
import torch
import torch.nn as nn


class DQN(nn.Module):
    """4 girdi -> 2 Q-değeri (NOOP, JUMP)."""

    def __init__(self, state_dim: int = 4, action_dim: int = 2, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
