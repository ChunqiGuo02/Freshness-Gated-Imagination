"""Probes that feed the freshness signal.

Three scalars per update: the dynamics KL and the reward loss, both taken
from the world-model update, and a policy-drift probe. The drift probe is
the negative mean log-likelihood of replayed actions under the current
policy; until that value is available it is the deviation of the actor
entropy from its running average.
"""
from __future__ import annotations


class RSSMProbeProvider:
    def __init__(self) -> None:
        self._prev_entropy_ema: float | None = None
        self._entropy_lambda: float = 0.95

    def get_all(
        self,
        kl_loss: float,
        reward_loss: float,
        actor_entropy: float | None = None,
        replay_logprob: float | None = None,
    ) -> dict[str, float]:
        if replay_logprob is not None:
            policy_drift = -float(replay_logprob)
        elif actor_entropy is not None:
            if self._prev_entropy_ema is None:
                self._prev_entropy_ema = actor_entropy
                policy_drift = 0.0
            else:
                policy_drift = actor_entropy - self._prev_entropy_ema
                self._prev_entropy_ema = (
                    self._entropy_lambda * self._prev_entropy_ema
                    + (1 - self._entropy_lambda) * actor_entropy
                )
        else:
            policy_drift = 0.0

        return {
            "kl": float(kl_loss),
            "reward": float(reward_loss),
            "policy_drift": float(policy_drift),
        }
