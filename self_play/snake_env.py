from __future__ import annotations

from dataclasses import dataclass
from typing import Deque

import numpy as np


Action = int


DIRS = {
    0: np.array([0, -1], dtype=np.int32),  # up
    1: np.array([0, 1], dtype=np.int32),  # down
    2: np.array([-1, 0], dtype=np.int32),  # left
    3: np.array([1, 0], dtype=np.int32),  # right
}

OPPOSITE = {0: 1, 1: 0, 2: 3, 3: 2}


@dataclass
class StepResult:
    obs: np.ndarray
    reward: float
    done: bool
    info: dict


class SnakeEnv:
    def __init__(
        self,
        size: int = 10,
        seed: int | None = None,
        step_penalty: float = -0.01,
        food_reward: float = 1.0,
        death_penalty: float = -1.0,
        forbid_reverse: bool = True,
        max_steps: int = 500,
    ) -> None:
        self.size = int(size)
        self.rng = np.random.default_rng(seed)
        self.step_penalty = float(step_penalty)
        self.food_reward = float(food_reward)
        self.death_penalty = float(death_penalty)
        self.forbid_reverse = bool(forbid_reverse)
        self.max_steps = int(max_steps)

        self.snake: Deque[tuple[int, int]] | None = None
        self.direction: int = 3
        self.food: tuple[int, int] | None = None
        self.steps: int = 0
        self.score: int = 0
        self.done: bool = False

    @property
    def obs_size(self) -> int:
        return 11

    @property
    def num_actions(self) -> int:
        return 4

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        cx = self.size // 2
        cy = self.size // 2
        self.snake = [(cx, cy), (cx - 1, cy), (cx - 2, cy)]
        self.direction = 3
        self.steps = 0
        self.score = 0
        self.done = False
        self._spawn_food()
        return self._get_obs()

    def step(self, action: Action) -> StepResult:
        if self.done:
            return StepResult(self._get_obs(), 0.0, True, self._info())

        action = int(action)
        if action not in DIRS:
            raise ValueError(f"invalid action {action}")

        if self.forbid_reverse and action == OPPOSITE[self.direction]:
            action = self.direction

        self.direction = action
        self.steps += 1

        head = np.array(self.snake[0], dtype=np.int32)
        new_head = head + DIRS[self.direction]
        nx, ny = int(new_head[0]), int(new_head[1])

        reward = self.step_penalty

        if nx < 0 or nx >= self.size or ny < 0 or ny >= self.size:
            self.done = True
            return StepResult(self._get_obs(), self.death_penalty, True, self._info())

        if (nx, ny) in self.snake:
            self.done = True
            return StepResult(self._get_obs(), self.death_penalty, True, self._info())

        self.snake.insert(0, (nx, ny))

        if (nx, ny) == self.food:
            self.score += 1
            reward += self.food_reward
            self._spawn_food()
        else:
            self.snake.pop()

        if self.steps >= self.max_steps:
            self.done = True

        return StepResult(self._get_obs(), reward, self.done, self._info())

    def _spawn_food(self) -> None:
        assert self.snake is not None
        empties = [
            (x, y)
            for y in range(self.size)
            for x in range(self.size)
            if (x, y) not in self.snake
        ]
        if not empties:
            self.food = None
            self.done = True
            return
        idx = int(self.rng.integers(0, len(empties)))
        self.food = empties[idx]

    def _danger(self, direction: int) -> int:
        head_x, head_y = self.snake[0]
        dx, dy = DIRS[direction]
        nx, ny = head_x + int(dx), head_y + int(dy)
        if nx < 0 or nx >= self.size or ny < 0 or ny >= self.size:
            return 1
        if (nx, ny) in self.snake:
            return 1
        return 0

    def _get_obs(self) -> np.ndarray:
        assert self.snake is not None
        assert self.food is not None

        head_x, head_y = self.snake[0]
        food_x, food_y = self.food

        up = 1 if food_y < head_y else 0
        down = 1 if food_y > head_y else 0
        left = 1 if food_x < head_x else 0
        right = 1 if food_x > head_x else 0

        dir_onehot = [0, 0, 0, 0]
        dir_onehot[self.direction] = 1

        left_of = {0: 2, 1: 3, 2: 1, 3: 0}
        right_of = {0: 3, 1: 2, 2: 0, 3: 1}

        danger_straight = self._danger(self.direction)
        danger_left = self._danger(left_of[self.direction])
        danger_right = self._danger(right_of[self.direction])

        obs = np.array(
            [
                danger_straight,
                danger_left,
                danger_right,
                up,
                down,
                left,
                right,
                *dir_onehot,
            ],
            dtype=np.float32,
        )
        return obs

    def _info(self) -> dict:
        return {
            "score": int(self.score),
            "length": int(len(self.snake)),
            "steps": int(self.steps),
            "direction": int(self.direction),
        }
