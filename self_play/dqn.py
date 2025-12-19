from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


class QNet(nn.Module):
    def __init__(self, obs_size: int, num_actions: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class EpsilonSchedule:
    start: float = 1.0
    end: float = 0.05
    decay_steps: int = 50_000

    def value(self, step: int) -> float:
        step = int(step)
        if step <= 0:
            return float(self.start)
        if step >= self.decay_steps:
            return float(self.end)
        frac = step / float(self.decay_steps)
        return float(self.start + frac * (self.end - self.start))


@torch.no_grad()
def select_action(
    q_net: QNet,
    obs: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    if float(rng.random()) < float(epsilon):
        return int(rng.integers(0, 4))

    x = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
    q = q_net(x)
    return int(torch.argmax(q, dim=1).item())
