"""Training entry point for Freshness-Gated Imagination on DreamerV3.

Rollout level: a freshness signal F, built from the dynamics loss, the
reward loss and a policy-drift probe, schedules the imagination horizon and
extra world-model updates; policy-weighted replay runs independently of F.
Step level: a path-trust weight from the RSSM prior entropy multiplies the
actor and critic loss weights after the discount-continuation product.
"""
import atexit
import json
import pathlib
import sys
import warnings

import hydra
import torch

import tools
from buffer import Buffer
from dreamer import Dreamer
from envs import make_envs
from trainer import OnlineTrainer

warnings.filterwarnings("ignore")
sys.path.append(str(pathlib.Path(__file__).parent))
torch.set_float32_matmul_precision("high")

from freshness.rolling_monitor import RollingFreshnessMonitor
from freshness.horizon_scheduler import HorizonScheduler
from freshness.probes_rssm import RSSMProbeProvider
from freshness.adaptive_k import AdaptiveReplayRatio
from freshness.policy_replay import PolicyWeightedReplay


class FreshnessPlugin:
    """Attaches the two trust levels to a Dreamer agent by patching its update."""

    def __init__(self, config):
        fc = getattr(config, "freshness", None)
        self.enabled = fc is not None and getattr(fc, "enabled", True)
        if not self.enabled:
            return

        self.probe_provider = RSSMProbeProvider()
        self.monitor = RollingFreshnessMonitor(
            weights={
                "kl": float(getattr(fc, "weights_kl", 0.4)),
                "reward": float(getattr(fc, "weights_reward", 0.3)),
                "policy_drift": float(getattr(fc, "weights_policy_drift", 0.3)),
            },
            alpha=float(getattr(fc, "alpha", 0.01)),
            lambda_smooth=float(getattr(fc, "lambda_smooth", 0.995)),
            tau_crisis=float(getattr(fc, "tau_crisis", 3.0)),
            warmup_steps=int(getattr(fc, "monitor_warmup", 100)),
        )
        self.scheduler = HorizonScheduler(
            horizons=list(getattr(fc, "horizons", [1, 3, 5, 8, 15, 20])),
            dwell_min=int(getattr(fc, "dwell_min", 50)),
            warmup_steps=int(getattr(fc, "scheduler_warmup", 0)),
        )

        self.adaptive_k_enabled = bool(getattr(fc, "adaptive_k_enabled", True))
        self.adaptive_k = AdaptiveReplayRatio(
            k_max=int(getattr(fc, "k_max", 5)),
            f_threshold_low=float(getattr(fc, "k_threshold_low", 0.3)),
            f_threshold_high=float(getattr(fc, "k_threshold_high", 1.0)),
            crisis_k=int(getattr(fc, "crisis_k", 3)),
            warmup_steps=int(getattr(fc, "k_warmup", 500)),
        )

        self.pw_enabled = bool(getattr(fc, "pw_enabled", True))
        self.policy_replay = PolicyWeightedReplay(
            enabled=self.pw_enabled,
            warmup_steps=int(getattr(fc, "pw_warmup", 500)),
            w_min=float(getattr(fc, "pw_w_min", 0.01)),
            w_max=float(getattr(fc, "pw_w_max", 10.0)),
            mode=str(getattr(fc, "pw_mode", "policy")),
            align=bool(getattr(fc, "pw_align", False)),
        )

        self.entropy_trunc_enabled = bool(getattr(fc, "entropy_trunc_enabled", False))
        self.entropy_trunc_quantile = getattr(fc, "entropy_trunc_quantile", None)
        if self.entropy_trunc_quantile is not None:
            self.entropy_trunc_quantile = float(self.entropy_trunc_quantile)
        self.entropy_trunc_threshold = getattr(fc, "entropy_trunc_threshold", None)
        if self.entropy_trunc_threshold is not None:
            self.entropy_trunc_threshold = float(self.entropy_trunc_threshold)
        self._last_trunc_ratio = 0.0
        self._last_mean_entropy = 0.0
        self.trunc_mode = str(getattr(fc, "trunc_mode", "soft"))
        self.trunc_temperature = float(getattr(fc, "trunc_temperature", 1.0))
        self.trunc_max_depth = getattr(fc, "trunc_max_depth", None)
        if self.trunc_max_depth is not None:
            self.trunc_max_depth = int(self.trunc_max_depth)
        self.log_interval = int(getattr(fc, "log_interval", 100))
        self._step_count = 0
        self._log: list[dict] = []
        self._current_F = 0.0
        self._logdir: pathlib.Path | None = None
        self._last_per_step_gates: list[float] = []
        self._current_crisis = False

    def step(self, agent, metrics: dict) -> None:
        """Update F from the latest losses and set the imagination horizon."""
        if not self.enabled:
            return

        self._step_count += 1

        kl_loss = float(metrics.get("loss/dyn", 0.0))
        rew_loss = float(metrics.get("loss/rew", 0.0))
        act_ent = metrics.get("action_entropy", None)
        if act_ent is not None:
            act_ent = float(act_ent)

        probes = self.probe_provider.get_all(
            kl_loss, rew_loss, act_ent,
            replay_logprob=getattr(self, '_last_replay_logprob', None),
        )

        F = self.monitor.update(probes)
        is_crisis = self.monitor.is_crisis()
        self._current_F = F
        self._current_crisis = is_crisis

        H, level = self.scheduler.schedule(F, is_crisis)
        agent.imag_horizon = H

        if self._step_count % self.log_interval == 0:
            # Advances the warm-up counter of the extra-update schedule, as in the reported runs.
            if self.adaptive_k_enabled:
                self.adaptive_k.get_extra_k(F, is_crisis)
            self._log.append({
                "step": self._step_count,
                "H": H,
                "level": level,
                "F": round(float(F), 4),
                "crisis": is_crisis,
                "kl": round(kl_loss, 4),
                "rew": round(rew_loss, 4),
                "extra_k": getattr(self, "_last_extra_k", 0),
                "pw_relevance": round(self.policy_replay.avg_relevance, 4) if self.pw_enabled else 0.0,
                "pw_ess_ratio": round(self.policy_replay.weight_stats.get("effective_batch_ratio", 1.0), 4) if self.pw_enabled else 1.0,
                "pw_dup_ratio": round(self.policy_replay.dup_ratio, 4) if self.pw_enabled else 0.0,
                "pw_invalid_rows": self.policy_replay.invalid_rows if self.pw_enabled else 0,
                "k_overhead": round(self.adaptive_k.overhead_ratio, 4) if self.adaptive_k_enabled else 0.0,
                "trunc_ratio": round(self._last_trunc_ratio, 4) if self.entropy_trunc_enabled else 0.0,
                "mean_prior_entropy": round(self._last_mean_entropy, 4) if self.entropy_trunc_enabled else 0.0,
                "per_step_gates": [round(g, 4) for g in self._last_per_step_gates] if self._last_per_step_gates else [],
            })

        if self._step_count % 5000 == 0 and self._logdir and self._log:
            self.save_log(self._logdir)

    def set_logdir(self, logdir: pathlib.Path) -> None:
        self._logdir = pathlib.Path(logdir)

    def save_log(self, logdir: pathlib.Path) -> None:
        if not self.enabled or not self._log:
            return
        self._logdir = pathlib.Path(logdir)
        path = self._logdir / "freshness_log.json"
        with open(path, "w") as f:
            json.dump(self._log, f, indent=2)

    def patch_agent(self, agent, replay_buffer) -> None:
        """Patch agent.update: replay, the normal update, the freshness step, extra WM updates."""
        if not self.enabled:
            return

        original_update = agent.update
        plugin = self

        # World-model-only update for the extra steps. Actor and value are frozen
        # and the LR scheduler is not advanced.
        from torch.amp import autocast

        def _cal_wm_grad(self_agent, data, initial):
            losses = {}
            metrics = {}
            B, T = data.shape

            embed = self_agent.encoder(data)
            post_stoch, post_deter, post_logit = self_agent.rssm.observe(
                embed, data["action"], initial, data["is_first"]
            )
            _, prior_logit = self_agent.rssm.prior(post_deter)
            dyn_loss, rep_loss = self_agent.rssm.kl_loss(
                post_logit, prior_logit, self_agent.kl_free
            )
            losses["dyn"] = torch.mean(dyn_loss)
            losses["rep"] = torch.mean(rep_loss)

            feat = self_agent.rssm.get_feat(post_stoch, post_deter)

            if self_agent.rep_loss == "dreamer":
                recon_losses = {
                    key: torch.mean(-dist.log_prob(data[key]))
                    for key, dist in self_agent.decoder(post_stoch, post_deter).items()
                }
                losses.update(recon_losses)
            elif self_agent.rep_loss == "r2dreamer":
                x1 = self_agent.prj(feat.reshape(B * T, -1))
                x2 = embed.reshape(B * T, -1).detach()
                x1_norm = (x1 - x1.mean(0)) / (x1.std(0) + 1e-8)
                x2_norm = (x2 - x2.mean(0)) / (x2.std(0) + 1e-8)
                c = torch.mm(x1_norm.T, x2_norm) / (B * T)
                invariance_loss = (torch.diagonal(c) - 1.0).pow(2).sum()
                off_diag = ~torch.eye(x1.shape[-1], dtype=torch.bool, device=x1.device)
                redundancy_loss = c[off_diag].pow(2).sum()
                losses["barlow"] = invariance_loss + self_agent.barlow_lambd * redundancy_loss
            elif self_agent.rep_loss == "infonce":
                x1 = self_agent.prj(feat.reshape(B * T, -1))
                x2 = embed.reshape(B * T, -1).detach()
                logits = torch.matmul(x1, x2.T)
                norm_logits = logits - torch.max(logits, 1)[0][:, None]
                labels = torch.arange(norm_logits.shape[0]).long().to(self_agent.device)
                losses["infonce"] = torch.nn.functional.cross_entropy(norm_logits, labels)

            losses["rew"] = torch.mean(-self_agent.reward(feat).log_prob(tools.to_f32(data["reward"])))
            cont_target = 1.0 - tools.to_f32(data["is_terminal"])
            losses["con"] = torch.mean(-self_agent.cont(feat).log_prob(cont_target))

            total_loss = sum(
                v * self_agent._loss_scales[k]
                for k, v in losses.items()
                if k in self_agent._loss_scales
            )
            self_agent._scaler.scale(total_loss).backward()

            metrics.update({f"loss/{name}": loss for name, loss in losses.items()})
            metrics["opt/wm_only_loss"] = total_loss
            return (post_stoch, post_deter), metrics

        def update_wm_only(self_agent, replay_buffer_arg):
            data, index, initial = replay_buffer_arg.sample()
            torch.compiler.cudagraph_mark_step_begin()
            p_data = self_agent.preprocess(data)

            for p in self_agent.actor.parameters():
                p.requires_grad_(False)
            for p in self_agent.value.parameters():
                p.requires_grad_(False)

            with autocast(device_type=self_agent.device.type, dtype=torch.float16):
                (stoch, deter), mets = _cal_wm_grad(self_agent, p_data, initial)

            self_agent._scaler.unscale_(self_agent._optimizer)
            self_agent._agc(self_agent._named_params.values())
            self_agent._scaler.step(self_agent._optimizer)
            self_agent._scaler.update()
            self_agent._optimizer.zero_grad(set_to_none=True)

            for p in self_agent.actor.parameters():
                p.requires_grad_(True)
            for p in self_agent.value.parameters():
                p.requires_grad_(True)

            replay_buffer_arg.update(index, stoch.detach(), deter.detach())
            return mets

        agent.update_wm_only = lambda rb=replay_buffer: update_wm_only(agent, rb)

        # Per-step gate: _imagine also returns the path-trust mask, which the
        # agent multiplies into the loss weights after the cumulative product.
        if plugin.entropy_trunc_enabled:
            original_imagine = agent._imagine

            def patched_imagine(start, imag_horizon):
                feats, actions, entropy_cont, mean_ent, per_step_gates = agent._imagine_adaptive(
                    start, imag_horizon,
                    entropy_threshold=plugin.entropy_trunc_threshold,
                    truncate_quantile=plugin.entropy_trunc_quantile,
                    trunc_mode=plugin.trunc_mode,
                    trunc_temperature=plugin.trunc_temperature,
                    trunc_max_depth=plugin.trunc_max_depth,
                )
                plugin._last_entropy_cont = entropy_cont
                plugin._last_trunc_ratio = 1.0 - entropy_cont.mean().item()
                plugin._last_mean_entropy = mean_ent.mean().item()
                plugin._last_per_step_gates = per_step_gates
                return feats, actions

            agent._imagine = patched_imagine

            def entropy_weight_hook(weight):
                ec = plugin._last_entropy_cont
                if ec is not None and ec.shape[1] == weight.shape[1]:
                    return weight * ec
                return weight

            object.__setattr__(agent, '_entropy_weight_hook', entropy_weight_hook)

        def patched_update(rb):
            if plugin.pw_enabled:
                original_sample = rb.sample
                data, index, initial = plugin.policy_replay.sample_policy_weighted(rb, agent)
                plugin._last_replay_logprob = plugin.policy_replay.avg_relevance
                _cached = [data, index, initial]
                _used = [False]

                def cached_sample():
                    if not _used[0]:
                        _used[0] = True
                        return _cached[0], _cached[1], _cached[2]
                    return original_sample()

                rb.sample = cached_sample
            else:
                data_probe, _, initial_probe = rb.sample()
                plugin._last_replay_logprob = plugin.policy_replay.mean_log_prob(
                    agent, data_probe, initial_probe
                )

            metrics = original_update(rb)

            plugin.step(agent, metrics)

            extra_k = 0
            if plugin.adaptive_k_enabled:
                extra_k = plugin.adaptive_k.get_extra_k(
                    plugin._current_F, plugin._current_crisis
                )
                for _ in range(extra_k):
                    agent.update_wm_only(rb)
            plugin._last_extra_k = extra_k

            if plugin.pw_enabled:
                rb.sample = original_sample

            return metrics

        agent.update = patched_update


@hydra.main(version_base=None, config_path="r2dreamer/configs", config_name="configs")
def main(config):
    tools.set_seed_everywhere(config.seed)
    if config.deterministic_run:
        tools.enable_deterministic_run()

    # A changing imag_horizon invalidates CUDA graphs, so torch.compile is turned off.
    if hasattr(config, "freshness") and getattr(config.freshness, "enabled", False):
        if hasattr(config.model, "compile") and config.model.compile:
            from omegaconf import OmegaConf
            with OmegaConf.read_write(config):
                config.model.compile = False

    logdir = pathlib.Path(config.logdir).expanduser()
    logdir.mkdir(parents=True, exist_ok=True)

    console_f = tools.setup_console_log(logdir, filename="console.log")
    atexit.register(lambda: console_f.close())

    print("Logdir", logdir)

    log = tools.Logger(logdir)
    log.log_hydra_config(config)

    replay_buffer = Buffer(config.buffer)

    print("Create envs.")
    train_envs, eval_envs, obs_space, act_space = make_envs(config.env)

    print("Simulate agent.")
    agent = Dreamer(
        config.model,
        obs_space,
        act_space,
    ).to(config.device)

    freshness_plugin = FreshnessPlugin(config)
    freshness_plugin.set_logdir(logdir)
    freshness_plugin.patch_agent(agent, replay_buffer)

    policy_trainer = OnlineTrainer(
        config.trainer, replay_buffer, log, logdir, train_envs, eval_envs
    )
    policy_trainer.begin(agent)

    freshness_plugin.save_log(logdir)

    items_to_save = {
        "agent_state_dict": agent.state_dict(),
        "optims_state_dict": tools.recursively_collect_optim_state_dict(agent),
    }
    torch.save(items_to_save, logdir / "latest.pt")


if __name__ == "__main__":
    main()
