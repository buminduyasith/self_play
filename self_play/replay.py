from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class Transition:
    s: np.ndarray
    a: int
    r: float
    s2: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000) -> None:
        self.capacity = int(capacity)
        self._buf: deque[Transition] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self._buf)

    def add(self, s: np.ndarray, a: int, r: float, s2: np.ndarray, done: bool) -> None:
        self._buf.append(
            Transition(
                s.astype(np.float32),
                int(a),
                float(r),
                s2.astype(np.float32),
                bool(done),
            )
        )

    def sample(self, batch_size: int, rng: np.random.Generator) -> Transition:
        idxs = rng.integers(0, len(self._buf), size=(batch_size,))
        ss = np.stack([self._buf[i].s for i in idxs])
        aa = np.array([self._buf[i].a for i in idxs], dtype=np.int64)
        rr = np.array([self._buf[i].r for i in idxs], dtype=np.float32)
        s2 = np.stack([self._buf[i].s2 for i in idxs])
        dd = np.array([self._buf[i].done for i in idxs], dtype=np.float32)

        return Transition(ss, aa, rr, s2, dd)
