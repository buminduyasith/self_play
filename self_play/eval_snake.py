from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .dqn import QNet
from .snake_env import SnakeEnv


def load_qnet(checkpoint_path: Path, obs_size: int, num_actions: int) -> QNet:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    q = QNet(obs_size, num_actions)
    q.load_state_dict(ckpt["model"])
    q.eval()
    return q


@torch.no_grad()
def eval_policy(
    checkpoint_path: Path, episodes: int = 50, size: int = 10, seed: int = 0
) -> dict:
    rng = np.random.default_rng(seed)
    env = SnakeEnv(size=size, seed=seed)
    q = load_qnet(checkpoint_path, env.obs_size, env.num_actions)

    scores = []
    lengths = []
    for _ in range(int(episodes)):
        obs = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
        while True:
            x = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
            action = int(torch.argmax(q(x), dim=1).item())
            sr = env.step(action)
            obs = sr.obs
            if sr.done:
                scores.append(sr.info["score"])
                lengths.append(sr.info["steps"])
                break

    return {
        "episodes": int(episodes),
        "avg_score": float(np.mean(scores)) if scores else 0.0,
        "avg_len": float(np.mean(lengths)) if lengths else 0.0,
        "min_score": int(np.min(scores)) if scores else 0,
        "max_score": int(np.max(scores)) if scores else 0,
    }
