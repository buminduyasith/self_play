from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam

from .dqn import EpsilonSchedule, QNet, select_action
from .replay import ReplayBuffer
from .snake_env import SnakeEnv


@dataclass
class LiveUiConfig:
    size: int = 10
    seed: int = 0

    cell_px: int = 32
    fps: int = 12

    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64

    replay_capacity: int = 50_000
    learning_starts: int = 1_000
    train_interval: int = 4
    target_update_interval: int = 1_000

    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 50_000

    max_steps_per_episode: int = 500

    save_on_exit: bool = True


def live_train_ui(cfg: LiveUiConfig, run_dir: Path) -> Path | None:
    try:
        import pygame
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "pygame is not installed. Run: uv sync (pygame is in pyproject dependencies)."
        ) from e

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(json.dumps(cfg.__dict__, indent=2))

    rng = np.random.default_rng(cfg.seed)
    env = SnakeEnv(size=cfg.size, seed=cfg.seed, max_steps=cfg.max_steps_per_episode)

    q = QNet(env.obs_size, env.num_actions)
    q_tgt = QNet(env.obs_size, env.num_actions)
    q_tgt.load_state_dict(q.state_dict())

    optim = Adam(q.parameters(), lr=cfg.lr)
    loss_fn = nn.SmoothL1Loss()

    buf = ReplayBuffer(capacity=cfg.replay_capacity)
    eps_sched = EpsilonSchedule(cfg.eps_start, cfg.eps_end, cfg.eps_decay_steps)

    pygame.init()
    w = cfg.size * cfg.cell_px
    h = cfg.size * cfg.cell_px
    screen = pygame.display.set_mode((w, h))
    clock = pygame.time.Clock()

    bg = (18, 18, 20)
    grid = (35, 35, 40)
    snake_head = (120, 220, 120)
    snake_body = (60, 160, 70)
    food = (230, 80, 70)

    def draw() -> None:
        screen.fill(bg)
        for x in range(cfg.size + 1):
            pygame.draw.line(
                screen, grid, (x * cfg.cell_px, 0), (x * cfg.cell_px, h), 1
            )
        for y in range(cfg.size + 1):
            pygame.draw.line(
                screen, grid, (0, y * cfg.cell_px), (w, y * cfg.cell_px), 1
            )

        if env.food is not None:
            fx, fy = env.food
            pygame.draw.rect(
                screen,
                food,
                pygame.Rect(
                    fx * cfg.cell_px + 2,
                    fy * cfg.cell_px + 2,
                    cfg.cell_px - 4,
                    cfg.cell_px - 4,
                ),
                border_radius=6,
            )

        if env.snake is not None:
            for i, (sx, sy) in enumerate(env.snake):
                color = snake_head if i == 0 else snake_body
                pygame.draw.rect(
                    screen,
                    color,
                    pygame.Rect(
                        sx * cfg.cell_px + 2,
                        sy * cfg.cell_px + 2,
                        cfg.cell_px - 4,
                        cfg.cell_px - 4,
                    ),
                    border_radius=6,
                )

        pygame.display.flip()

    def save_checkpoint(step: int) -> Path:
        ckpt = run_dir / "q_net.pt"
        torch.save(
            {"step": int(step), "model": q.state_dict(), "cfg": cfg.__dict__}, ckpt
        )
        return ckpt

    step = 0
    last_loss = 0.0
    best_score = 0
    scores_window: list[int] = []

    obs = env.reset(seed=cfg.seed)

    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    raise KeyboardInterrupt
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    raise KeyboardInterrupt

            step += 1
            epsilon = eps_sched.value(step)
            action = select_action(q, obs, epsilon=epsilon, rng=rng)
            sr = env.step(action)

            buf.add(obs, action, sr.reward, sr.obs, sr.done)
            obs = sr.obs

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
                ep_score = int(sr.info["score"])
                best_score = max(best_score, ep_score)
                scores_window.append(ep_score)
                if len(scores_window) > 100:
                    scores_window.pop(0)
                obs = env.reset(seed=int(rng.integers(0, 2**31 - 1)))

            avg_score = float(np.mean(scores_window)) if scores_window else 0.0
            pygame.display.set_caption(
                "Snake Live RL | "
                f"score={env.score} len={len(env.snake or [])} "
                f"best={best_score} avg100={avg_score:.2f} "
                f"eps={epsilon:.2f} loss={last_loss:.3f} replay={len(buf)} step={step}"
            )

            draw()
            clock.tick(cfg.fps)

    except KeyboardInterrupt:
        if cfg.save_on_exit:
            return save_checkpoint(step)
        return None
    finally:
        pygame.quit()
