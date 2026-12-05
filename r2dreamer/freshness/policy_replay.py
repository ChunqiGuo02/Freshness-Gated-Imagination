"""Policy-weighted replay.

One batch is drawn from the buffer and its rows are redrawn with
replacement, in proportion to w_i = clip(pi(a_i | s_i), w_min, w_max)
under the current policy. `mode="uniform"` redraws with equal weights and
isolates the effect of resampling from the effect of the weights.

Two variants differ in what travels with a redrawn row:

  align=False  row-resampled (R). Observation rows are redrawn; the buffer
               index and the stored latent context stay in batch order, so
               most rows start from a context recorded on another trajectory.
  align=True   context-aligned (C). Each redrawn row keeps its own index
               and latent context.
"""

import torch


class PolicyWeightedReplay:
    def __init__(
        self,
        enabled: bool = True,
        warmup_steps: int = 5000,
        w_min: float = 0.01,
        w_max: float = 10.0,
        mode: str = "policy",
        align: bool = False,
    ):
        if mode not in ("policy", "uniform"):
            raise ValueError(f"unknown pw_mode: {mode}")
        self.enabled = enabled
        self.warmup_steps = warmup_steps
        self.w_min = w_min
        self.w_max = w_max
        self.mode = mode
        self.align = align

        self._step = 0
        self._last_dup_ratio = 0.0
        self._last_invalid_rows = 0
        self._relevance_history: list[float] = []
        self._last_weight_stats: dict[str, float] = {}

    def sample_policy_weighted(self, replay_buffer, agent) -> tuple:
        """Return (data, index, initial) like `replay_buffer.sample()`."""
        self._step += 1
        if not self.enabled or self._step < self.warmup_steps:
            return replay_buffer.sample()

        data, index, initial = replay_buffer.sample()

        if self.mode == "uniform":
            B = data["action"].shape[0]
            weights = torch.full((B,), 1.0 / B, device=data["action"].device)
            mean_logprob = 0.0
        else:
            try:
                weights, mean_logprob = self._compute_sample_weights(agent, data, initial)
            except ValueError:
                if self.align:
                    raise
                # A batch that contains an episode-end row (zeroed action,
                # outside the support of a discrete policy) is passed through
                # without resampling.
                self._relevance_history.append(0.0)
                return data, index, initial
            B = weights.shape[0]

        resampled_idx = torch.multinomial(weights, B, replacement=True)
        self._last_dup_ratio = 1.0 - resampled_idx.unique().numel() / B
        data = {k: v[resampled_idx] for k, v in data.items()}

        if not self.align:
            # The relevance probe is not recorded on this path.
            self._relevance_history.append(0.0)
            return data, index, initial

        index = [ind[resampled_idx] for ind in index] if index is not None else None
        initial = (initial[0][resampled_idx], initial[1][resampled_idx])
        self._relevance_history.append(mean_logprob)
        self._last_weight_stats = {
            "w_mean": float(weights.mean().item()),
            "w_std": float(weights.std().item()),
            "w_max": float(weights.max().item()),
            "w_min": float(weights.min().item()),
            "effective_batch_ratio": float(
                (weights.sum() ** 2 / (weights ** 2).sum()).item() / B
            ),
        }
        return data, index, initial

    @torch.no_grad()
    def _compute_sample_weights(self, agent, data, initial) -> tuple[torch.Tensor, float]:
        feat = agent.rssm.get_feat(initial[0], initial[1])
        action_dist = agent._frozen_actor(feat)

        act = data["action"][:, 0]
        invalid = None
        try:
            log_prob = action_dist.log_prob(act)
        except ValueError:
            if not self.align:
                raise
            # The trainer zeroes the action on episode-end transitions. Those
            # rows carry no policy signal: score a placeholder action and give
            # them the mean weight of the valid rows.
            invalid = act.abs().sum(-1) == 0
            if not bool(invalid.any()):
                raise
            safe = act.clone()
            safe[invalid] = 0.0
            safe[invalid, 0] = 1.0
            log_prob = action_dist.log_prob(safe)

        valid = ~invalid if invalid is not None else None
        mean_logprob = float((log_prob[valid] if valid is not None else log_prob).mean().item())

        clipped = torch.clamp(log_prob.exp(), self.w_min, self.w_max)
        if valid is not None:
            clipped = torch.where(valid, clipped, clipped[valid].mean())
        self._last_invalid_rows = int(invalid.sum()) if invalid is not None else 0

        return clipped / clipped.sum(), mean_logprob

    @torch.no_grad()
    def mean_log_prob(self, agent, data, initial) -> float:
        """Mean log-likelihood of replayed first actions under the current policy."""
        feat = agent.rssm.get_feat(initial[0], initial[1])
        try:
            log_prob = agent._frozen_actor(feat).log_prob(data["action"][:, 0])
        except ValueError:
            return 0.0
        return float(log_prob.mean().item())

    @property
    def avg_relevance(self) -> float:
        if not self._relevance_history:
            return 0.0
        recent = self._relevance_history[-100:]
        return sum(recent) / len(recent)

    @property
    def dup_ratio(self) -> float:
        return float(self._last_dup_ratio)

    @property
    def invalid_rows(self) -> int:
        return int(self._last_invalid_rows)

    @property
    def weight_stats(self) -> dict[str, float]:
        return dict(self._last_weight_stats)
