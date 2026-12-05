"""Imagination-horizon scheduler.

The horizon moves over a list of levels, by default {1, 3, 5, 8, 15, 20}.
It starts at the second-longest level (15, the DreamerV3 default), moves one
level up when the freshness signal F falls below that level's upgrade
threshold, one level down when F rises above its downgrade threshold, and
drops to the shortest level when the monitor reports a crisis.
"""
from __future__ import annotations

import numpy as np


class HorizonScheduler:
    def __init__(
        self,
        horizons: list[int] | None = None,
        thresholds_up: list[float] | None = None,
        thresholds_down: list[float] | None = None,
        dwell_min: int = 50,
        warmup_steps: int = 0,
    ) -> None:
        # horizons is sorted ascending; each threshold list has one entry per pair of
        # adjacent levels. A level is held for at least dwell_min updates; the first
        # warmup_steps updates use the shortest level.
        self.horizons = horizons or [1, 3, 5, 8, 15, 20]
        n = len(self.horizons)

        self.thresholds_up = thresholds_up or [-0.3] * (n - 1)
        self.thresholds_down = thresholds_down or [2.0, 1.2, 0.8, 0.5, 0.4][: n - 1]

        if len(self.thresholds_up) != n - 1:
            self.thresholds_up = list(np.linspace(-0.3, -0.1, n - 1))
        if len(self.thresholds_down) != n - 1:
            self.thresholds_down = list(np.linspace(0.5, 2.0, n - 1))

        self.dwell_min = int(dwell_min)
        self.warmup_steps = int(warmup_steps)

        self.current_level = max(len(self.horizons) - 2, 0)
        self._steps = 0
        self._steps_since_switch = self.dwell_min
        self.switch_count = 0

    def schedule(self, F: float, is_crisis: bool) -> tuple[int, int]:
        """Return (horizon, level) for this update."""
        self._steps += 1

        if self._steps <= self.warmup_steps:
            self.current_level = 0
            return self.horizons[0], 0

        if is_crisis:
            if self.current_level != 0:
                self.current_level = 0
                self.switch_count += 1
                self._steps_since_switch = 0
            self._steps_since_switch += 1
            return self.horizons[0], 0

        if self._steps_since_switch < self.dwell_min:
            self._steps_since_switch += 1
            return self.horizons[self.current_level], self.current_level

        target = self.current_level

        if self.current_level < len(self.horizons) - 1:
            up_threshold = self.thresholds_up[self.current_level]
            if F < up_threshold:
                target = self.current_level + 1

        if target == self.current_level and self.current_level > 0:
            down_threshold = self.thresholds_down[self.current_level - 1]
            if F > down_threshold:
                target = self.current_level - 1

        if target != self.current_level:
            self.current_level = target
            self.switch_count += 1
            self._steps_since_switch = 0

        self._steps_since_switch += 1
        return self.horizons[self.current_level], self.current_level
