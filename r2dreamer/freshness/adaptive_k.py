"""Extra world-model updates driven by the freshness signal."""


class AdaptiveReplayRatio:
    """Number of world-model updates to run on top of the regular one."""

    def __init__(
        self,
        k_max: int = 5,
        f_threshold_low: float = 0.3,
        f_threshold_high: float = 1.0,
        crisis_k: int = 3,
        warmup_steps: int = 500,
    ):
        self.k_max = k_max
        self.f_threshold_low = f_threshold_low
        self.f_threshold_high = f_threshold_high
        self.crisis_k = crisis_k
        self.warmup_steps = warmup_steps

        self._step = 0
        self._total_extra_updates = 0

    def get_extra_k(self, F: float, is_crisis: bool) -> int:
        self._step += 1

        if self._step < self.warmup_steps:
            return 0

        if is_crisis:
            extra = self.crisis_k
            self._total_extra_updates += extra
            return extra

        if F > self.f_threshold_high:
            extra = self.k_max - 1
        elif F > self.f_threshold_low:
            extra = 1
        else:
            extra = 0

        self._total_extra_updates += extra
        return extra

    @property
    def overhead_ratio(self) -> float:
        if self._step == 0:
            return 0.0
        return self._total_extra_updates / self._step
