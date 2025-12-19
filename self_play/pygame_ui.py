from __future__ import annotations

from dataclasses import dataclass

from .snake_env import SnakeEnv


@dataclass
class UiConfig:
    cell_px: int = 32
    fps: int = 12


def play_loop_ui(env: SnakeEnv, policy_fn, cfg: UiConfig) -> int:
    try:
        import pygame
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "pygame is not installed. Run: uv add pygame && uv sync"
        ) from e

    if env.snake is None or env.food is None:
        env.reset()

    pygame.init()

    size = env.size
    w = size * cfg.cell_px
    h = size * cfg.cell_px
    screen = pygame.display.set_mode((w, h))
    clock = pygame.time.Clock()

    bg = (18, 18, 20)
    grid = (35, 35, 40)
    snake_head = (120, 220, 120)
    snake_body = (60, 160, 70)
    food = (230, 80, 70)

    obs = env.reset()

    def draw() -> None:
        screen.fill(bg)

        for x in range(size + 1):
            pygame.draw.line(
                screen, grid, (x * cfg.cell_px, 0), (x * cfg.cell_px, h), 1
            )
        for y in range(size + 1):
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

        pygame.display.set_caption(
            f"Snake RL | score={env.score} length={len(env.snake or [])} step={env.steps}"
        )
        pygame.display.flip()

    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return int(env.score)
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    return int(env.score)

            action = int(policy_fn(obs, env))
            sr = env.step(action)
            obs = sr.obs

            draw()

            if sr.done:
                # show final frame briefly
                clock.tick(cfg.fps)
                return int(env.score)

            clock.tick(cfg.fps)
    except KeyboardInterrupt:
        return int(env.score)
    finally:
        pygame.quit()
