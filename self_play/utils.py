from __future__ import annotations

import random
import time
from dataclasses import dataclass

import numpy as np


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


@dataclass
class Rate:
    last_t: float = time.perf_counter()
    last_n: int = 0

    def per_sec(self, n_total: int) -> float:
        now = time.perf_counter()
        dt = now - self.last_t
        dn = n_total - self.last_n
        if dt <= 0:
            return 0.0
        self.last_t = now
        self.last_n = n_total
        return float(dn) / float(dt)
