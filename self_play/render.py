from __future__ import annotations

import os
import sys
import time

from .snake_env import SnakeEnv


def render_ascii(env: SnakeEnv) -> str:
    if env.snake is None or env.food is None:
        return ""

    size = env.size
    grid = [[" "] * size for _ in range(size)]

    fx, fy = env.food
    grid[fy][fx] = "*"

    for i, (x, y) in enumerate(env.snake):
        grid[y][x] = "@" if i == 0 else "o"

    lines = []
    lines.append(f"score={env.score} length={len(env.snake)} step={env.steps}")
    lines.append("+" + ("-" * size) + "+")
    for row in grid:
        lines.append("|" + "".join(row) + "|")
    lines.append("+" + ("-" * size) + "+")
    return "\n".join(lines)


def play_loop(
    env: SnakeEnv,
    policy_fn,
    fps: float = 10.0,
    max_steps: int | None = None,
    clear_screen: bool = True,
    render: bool = True,
    render_every: int = 1,
) -> int:
    delay = 0.0 if fps <= 0 else 1.0 / float(fps)
    render_every = max(1, int(render_every))
    obs = env.reset()

    try:
        while True:
            if max_steps is not None and env.steps >= max_steps:
                break

            action = int(policy_fn(obs, env))
            sr = env.step(action)
            obs = sr.obs

            if render and (env.steps % render_every == 0 or sr.done):
                if clear_screen:
                    sys.stdout.write("\x1b[2J\x1b[H")
                sys.stdout.write(render_ascii(env) + "\n")
                sys.stdout.flush()

            if sr.done:
                break
            if delay > 0:
                time.sleep(delay)
    except KeyboardInterrupt:
        pass

    return int(env.score)
