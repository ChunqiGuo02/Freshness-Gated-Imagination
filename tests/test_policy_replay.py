import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "r2dreamer"))

from freshness.policy_replay import PolicyWeightedReplay  # noqa: E402

B, T, A = 8, 4, 5


class Buffer:
    """Every field of row i carries the value i, so rows can be traced after resampling."""

    def __init__(self, zero_action_row=None):
        self.zero_action_row = zero_action_row

    def sample(self):
        rows = torch.arange(B, dtype=torch.float32)
        action = torch.zeros(B, T, A)
        action[:, :, 0] = 1.0
        if self.zero_action_row is not None:
            action[self.zero_action_row, 0] = 0.0
        data = {"action": action, "obs": rows.view(B, 1, 1).expand(B, T, 3).clone()}
        index = [torch.arange(B), torch.arange(B) + 100]
        initial = (rows.view(B, 1).clone(), rows.view(B, 1).clone())
        return data, index, initial


class OneHotPolicy:
    def __init__(self):
        self.calls = 0

    def log_prob(self, action):
        self.calls += 1
        if (action.sum(-1) == 0).any():
            raise ValueError("action outside the support")
        return torch.linspace(-2.0, -0.1, action.shape[0])


class Agent:
    def __init__(self):
        self.policy = OneHotPolicy()
        self.rssm = self

    def get_feat(self, stoch, deter):
        return torch.cat([stoch, deter], -1)

    def _frozen_actor(self, feat):
        return self.policy


def sampler(**kwargs):
    return PolicyWeightedReplay(warmup_steps=0, **kwargs)


def source_rows(data):
    return data["obs"][:, 0, 0].long()


@pytest.mark.parametrize("mode", ["policy", "uniform"])
def test_row_resampled_keeps_index_and_context_in_batch_order(mode):
    torch.manual_seed(0)
    data, index, initial = sampler(mode=mode, align=False).sample_policy_weighted(Buffer(), Agent())
    assert not torch.equal(source_rows(data), torch.arange(B))
    assert torch.equal(index[0], torch.arange(B))
    assert torch.equal(initial[0][:, 0].long(), torch.arange(B))


@pytest.mark.parametrize("mode", ["policy", "uniform"])
def test_context_aligned_moves_index_and_context_with_the_row(mode):
    torch.manual_seed(0)
    data, index, initial = sampler(mode=mode, align=True).sample_policy_weighted(Buffer(), Agent())
    rows = source_rows(data)
    assert not torch.equal(rows, torch.arange(B))
    assert torch.equal(index[0], rows)
    assert torch.equal(index[1], rows + 100)
    assert torch.equal(initial[0][:, 0].long(), rows)
    assert torch.equal(initial[1][:, 0].long(), rows)


def test_policy_mode_favours_likely_actions():
    torch.manual_seed(0)
    replay, agent, counts = sampler(mode="policy", align=True), Agent(), torch.zeros(B)
    for _ in range(400):
        data, _, _ = replay.sample_policy_weighted(Buffer(), agent)
        counts += torch.bincount(source_rows(data), minlength=B)
    assert counts[-1] > 2 * counts[0]


def test_uniform_mode_does_not_query_the_policy():
    agent = Agent()
    sampler(mode="uniform", align=True).sample_policy_weighted(Buffer(), agent)
    assert agent.policy.calls == 0


def test_episode_end_row_row_resampled_passes_the_batch_through():
    torch.manual_seed(0)
    data, index, initial = sampler(align=False).sample_policy_weighted(Buffer(zero_action_row=3), Agent())
    assert torch.equal(source_rows(data), torch.arange(B))
    assert torch.equal(index[0], torch.arange(B))


def test_episode_end_row_context_aligned_still_resamples():
    torch.manual_seed(0)
    replay = sampler(align=True)
    data, index, _ = replay.sample_policy_weighted(Buffer(zero_action_row=3), Agent())
    assert replay.invalid_rows == 1
    assert torch.equal(index[0], source_rows(data))


class RejectingPolicy:
    def log_prob(self, action):
        raise ValueError("action outside the support")


@pytest.mark.parametrize("align", [False, True])
def test_unscorable_batch_without_episode_end_row(align):
    agent = Agent()
    agent.policy = RejectingPolicy()
    replay = sampler(align=align)
    if align:
        with pytest.raises(ValueError):
            replay.sample_policy_weighted(Buffer(), agent)
    else:
        data, _, _ = replay.sample_policy_weighted(Buffer(), agent)
        assert torch.equal(source_rows(data), torch.arange(B))


def test_warmup_returns_the_buffer_sample():
    replay = PolicyWeightedReplay(warmup_steps=10, align=True)
    data, index, _ = replay.sample_policy_weighted(Buffer(), Agent())
    assert torch.equal(source_rows(data), torch.arange(B))
    assert torch.equal(index[0], torch.arange(B))
