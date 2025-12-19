from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from tqdm import tqdm

from .dqn import EpsilonSchedule, QNet, select_action
from .replay import ReplayBuffer
from .snake_env import SnakeEnv
from .utils import Rate


@dataclass
class TrainConfig:
    size: int = 10
    seed: int = 0
    total_steps: int = 100_000
    max_steps_per_episode: int = 500

    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    replay_capacity: int = 50_000
    learning_starts: int = 1_000

    target_update_interval: int = 1_000
    train_interval: int = 4

    log_interval: int = 1_000
    checkpoint_interval: int = 10_000

    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 50_000


def train_dqn(cfg: TrainConfig, run_dir: Path) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.seed)
    env = SnakeEnv(size=cfg.size, seed=cfg.seed, max_steps=cfg.max_steps_per_episode)

    q = QNet(env.obs_size, env.num_actions)
    q_tgt = QNet(env.obs_size, env.num_actions)
    q_tgt.load_state_dict(q.state_dict())

    optim = Adam(q.parameters(), lr=cfg.lr)
    loss_fn = nn.SmoothL1Loss()

    buf = ReplayBuffer(capacity=cfg.replay_capacity)
    eps = EpsilonSchedule(cfg.eps_start, cfg.eps_end, cfg.eps_decay_steps)

    obs = env.reset(seed=cfg.seed)

    episode_score = 0
    episode_len = 0
    scores_window: list[int] = []
    lens_window: list[int] = []

    last_loss = 0.0
    rate = Rate()

    meta_path = run_dir / "meta.json"
    meta_path.write_text(json.dumps(cfg.__dict__, indent=2))

    pbar = tqdm(total=cfg.total_steps, dynamic_ncols=True)

    def save_checkpoint(step: int) -> Path:
        ckpt = run_dir / "checkpoints" / f"q_net_step_{step}.pt"
        torch.save(
            {
                "step": int(step),
                "model": q.state_dict(),
                "cfg": cfg.__dict__,
            },
            ckpt,
        )
        latest = run_dir / "q_net.pt"
        try:
            if latest.exists():
                latest.unlink()
        except OSError:
            pass
        torch.save(
            {"step": int(step), "model": q.state_dict(), "cfg": cfg.__dict__}, latest
        )
        return latest

    try:
        for step in range(1, cfg.total_steps + 1):
            epsilon = eps.value(step)
            action = select_action(q, obs, epsilon=epsilon, rng=rng)
            sr = env.step(action)

            buf.add(obs, action, sr.reward, sr.obs, sr.done)
            obs = sr.obs

            episode_score = sr.info["score"]
            episode_len = sr.info["steps"]

            if (
                step >= cfg.learning_starts
                and step % cfg.train_interval == 0
                and len(buf) >= cfg.batch_size
            ):
                batch = buf.sample(cfg.batch_size, rng=rng)

                s = torch.from_numpy(batch.s)
                a = torch.from_numpy(batch.a)
                r = torch.from_numpy(batch.r)
                s2 = torch.from_numpy(batch.s2)
                done = torch.from_numpy(batch.done)

                q_sa = q(s).gather(1, a.view(-1, 1)).squeeze(1)
                with torch.no_grad():
                    q_next = q_tgt(s2).max(dim=1).values
                    target = r + cfg.gamma * (1.0 - done) * q_next

                loss = loss_fn(q_sa, target)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
                last_loss = float(loss.item())

            if step % cfg.target_update_interval == 0:
                q_tgt.load_state_dict(q.state_dict())

            if sr.done:
                scores_window.append(int(episode_score))
                lens_window.append(int(episode_len))
                if len(scores_window) > 100:
                    scores_window.pop(0)
                    lens_window.pop(0)
                obs = env.reset(seed=int(rng.integers(0, 2**31 - 1)))

            if step % cfg.log_interval == 0:
                sps = rate.per_sec(step)
                avg_score = float(np.mean(scores_window)) if scores_window else 0.0
                avg_len = float(np.mean(lens_window)) if lens_window else 0.0
                pbar.set_postfix(
                    {
                        "avg_score": f"{avg_score:.2f}",
                        "avg_len": f"{avg_len:.1f}",
                        "eps": f"{epsilon:.2f}",
                        "loss": f"{last_loss:.3f}",
                        "sps": f"{sps:.0f}",
                        "replay": len(buf),
                    }
                )

            if step % cfg.checkpoint_interval == 0:
                save_checkpoint(step)

            pbar.update(1)

    except KeyboardInterrupt:
        pass
    finally:
        pbar.close()

    return save_checkpoint(cfg.total_steps)
