"""Calibration probe for the prior-entropy signal.

Rolls out evaluation episodes from a checkpoint and records, at every step,
the RSSM one-step prior entropy, the posterior-prior KL of the realized
transition and the absolute reward error. Reports the Spearman correlation
between entropy and KL, the AUROC for flagging the highest-error steps, the
confidently-wrong rate and a ten-bin reliability table, and stores the raw
pairs.

    python scripts/diagnostic_entropy_calibration.py --logdir <run dir> \
        [--ckpt <run dir>/ckpt_500000.pt] --output calibration.json

Needs scipy and scikit-learn.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_R2D = _HERE.parent / "r2dreamer"
sys.path.insert(0, str(_R2D))

from omegaconf import OmegaConf  # noqa: E402

try:
    from scipy import stats as _stats
    from sklearn.metrics import roc_auc_score
except ImportError as e:
    print(f"missing dependency: {e}. Install with `pip install scipy scikit-learn`.")
    sys.exit(2)


class _SingleEnvInProcess:
    """One environment stepped in this process, with the interface of ParallelEnv.step."""

    def __init__(self, env):
        self.env = env
        self.env_num = 1
        self.observation_space = env.observation_space
        self.action_space = env.action_space

    def step(self, action, done):
        from tensordict import TensorDict
        a = action.detach().cpu().numpy()[0]
        if bool(done[0]):
            obs = self.env.reset()
            rew, dn = 0.0, False
        else:
            obs, rew, dn, _ = self.env.step(a)
        obs_t = {k: torch.as_tensor(np.asarray(v)[None], device="cpu")
                 for k, v in obs.items()}
        td = TensorDict({**obs_t,
                         "reward": torch.as_tensor([rew], dtype=torch.float32)},
                        batch_size=(1,), device="cpu")
        for key in td.keys():
            if td[key].ndim == 1:
                td[key] = td[key].unsqueeze(-1)
        return td, torch.as_tensor([bool(dn)])


def load_config_and_agent(logdir: Path, device: str, ckpt_path=None):
    cfg_path = logdir / ".hydra" / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"no Hydra config at {cfg_path}"
        )
    config = OmegaConf.load(cfg_path)
    config.device = device
    if ckpt_path is None:
        ckpt_path = logdir / "latest.pt"
    # Only episodes of evaluation env 0 are used, so one environment is enough.
    config.env.env_num = 1
    config.env.eval_episode_num = 1

    from dreamer import Dreamer

    if str(device) == "cpu":
        # On CPU the environment runs in this process instead of in worker processes.
        from envs import make_env
        raw_env = make_env(config.env, 0)
        eval_envs = _SingleEnvInProcess(raw_env)
        train_envs = eval_envs
        obs_space, act_space = raw_env.observation_space, raw_env.action_space
    else:
        from envs import make_envs
        train_envs, eval_envs, obs_space, act_space = make_envs(config.env)
    agent = Dreamer(config.model, obs_space, act_space).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    agent.load_state_dict(ckpt["agent_state_dict"])
    agent.eval()

    return config, agent, train_envs, eval_envs


@torch.no_grad()
def collect_episodes(agent, envs, n_episodes: int, device: str):
    """Roll out n_episodes episodes; return obs (1,T,*), action (1,T,A), reward and is_first (1,T)."""
    obs_buf = {k: [] for k in envs.observation_space.spaces.keys()}
    act_buf, rew_buf, first_buf = [], [], []

    # As in trainer.eval(): done=True makes step() reset that environment. Each
    # observation is stored with the action that produced it, as in the replay buffer.
    done = torch.ones(envs.env_num, dtype=torch.bool, device=agent.device)
    agent_state = agent.get_initial_state(envs.env_num)
    act = agent_state["prev_action"].clone()
    completed = 0

    while completed < n_episodes:
        trans_cpu, done_cpu = envs.step(act.detach().to("cpu"), done.detach().to("cpu"))
        trans = trans_cpu.to(agent.device)
        done = done_cpu.to(agent.device)
        trans["action"] = act

        for k in obs_buf:
            obs_buf[k].append(trans[k][0].cpu().numpy())
        act_buf.append(act[0].detach().cpu().numpy())
        rew_buf.append(float(trans["reward"][0].cpu().item()))
        first_buf.append(bool(trans["is_first"][0].cpu().item()))

        act, agent_state = agent.act(trans, agent_state, eval=True)
        if bool(done[0].cpu().item()):
            completed += 1
            print(f"  episode {completed}/{n_episodes}, total steps={len(act_buf)}")

    T = len(act_buf)
    out = {
        "obs":      {k: torch.from_numpy(np.stack(v)).unsqueeze(0).to(device) for k, v in obs_buf.items()},
        "action":   torch.from_numpy(np.stack(act_buf)).unsqueeze(0).to(device),
        "reward":   torch.tensor(rew_buf, dtype=torch.float32, device=device).unsqueeze(0),
        "is_first": torch.tensor(first_buf, dtype=torch.bool, device=device).unsqueeze(0),
    }
    return out, T


@torch.no_grad()
def measure_entropy_error_pairs(agent, traj, device: str):
    """Per-step prior entropy, posterior-prior KL and absolute reward error, with episode labels."""
    p_obs = agent.preprocess(traj["obs"])
    # The encoder has no temporal dependence, so it is applied in chunks to bound memory.
    _T = next(iter(p_obs.values())).shape[1]
    _CH = 128
    _chunks = []
    for _i in range(0, _T, _CH):
        _slice = {k: v[:, _i:_i + _CH] for k, v in p_obs.items()}
        _chunks.append(agent.encoder(_slice))
    embed = torch.cat(_chunks, dim=1)
    del _chunks, p_obs
    actions = traj["action"]
    is_first = traj["is_first"]

    init = agent.rssm.initial(1)
    post_stoch, post_deter, post_logits = agent.rssm.observe(
        embed, actions, init, is_first
    )

    T = embed.shape[1]
    prior_ents, post_kls, rew_errs = [], [], []
    ep_ids, t_in_eps = [], []
    # Episode id and step within the episode, for resampling whole episodes.
    _first_flags = is_first[0].detach().cpu().numpy().astype(bool)
    _ep_of_t, _tin_of_t = [], []
    _ep, _start = -1, 0
    for _t in range(T):
        if _first_flags[_t]:
            _ep += 1
            _start = _t
        _ep_of_t.append(_ep)
        _tin_of_t.append(_t - _start)

    for t in range(1, T):
        # No prior across an episode boundary.
        if bool(is_first[0, t].item()):
            continue
        prev_stoch = post_stoch[:, t - 1]
        prev_deter = post_deter[:, t - 1]
        # actions[:, t] moves the state from t-1 to t, as in rssm.observe.
        prev_act = actions[:, t]

        new_stoch, new_deter = agent.rssm.img_step(prev_stoch, prev_deter, prev_act)
        _stoch_sample, prior_logit = agent.rssm.prior(new_deter)
        prior_dist = agent.rssm.get_dist(prior_logit)
        prior_ent = prior_dist.entropy()

        post_dist = agent.rssm.get_dist(post_logits[:, t])
        kl = torch.distributions.kl.kl_divergence(post_dist, prior_dist)

        feat = agent.rssm.get_feat(post_stoch[:, t], post_deter[:, t])
        r_pred = agent.reward(feat).mode().squeeze(-1)
        r_err = (r_pred - traj["reward"][:, t]).abs()

        prior_ents.append(float(prior_ent.item()))
        post_kls.append(float(kl.item()))
        rew_errs.append(float(r_err.item()))
        ep_ids.append(int(_ep_of_t[t]))
        t_in_eps.append(int(_tin_of_t[t]))

    return (np.array(prior_ents), np.array(post_kls), np.array(rew_errs),
            np.array(ep_ids), np.array(t_in_eps))


def compute_diagnostics(prior_entropy, kl_error, reward_error):
    results = {"n_samples": int(prior_entropy.size)}

    sp_kl = _stats.spearmanr(prior_entropy, kl_error)
    pe_kl = _stats.pearsonr(prior_entropy, kl_error)
    sp_r = _stats.spearmanr(prior_entropy, reward_error)
    results["spearman_kl"]    = {"rho": float(sp_kl.statistic), "p": float(sp_kl.pvalue)}
    results["pearson_kl"]     = {"r":   float(pe_kl.statistic), "p": float(pe_kl.pvalue)}
    results["spearman_reward"] = {"rho": float(sp_r.statistic),  "p": float(sp_r.pvalue)}

    # Reliability table: ten bins by quantile of prior entropy.
    n_bins = 10
    edges = np.quantile(prior_entropy, np.linspace(0, 1, n_bins + 1))
    rel = []
    for i in range(n_bins):
        if i < n_bins - 1:
            m = (prior_entropy >= edges[i]) & (prior_entropy < edges[i + 1])
        else:
            m = (prior_entropy >= edges[i]) & (prior_entropy <= edges[i + 1])
        if m.sum() > 0:
            rel.append({
                "bin": i,
                "mean_entropy": float(prior_entropy[m].mean()),
                "mean_kl_error": float(kl_error[m].mean()),
                "mean_reward_error": float(reward_error[m].mean()),
                "count": int(m.sum()),
            })
    results["reliability_diagram"] = rel

    # AUROC of entropy for flagging the highest-error steps.
    for pct, label in [(80, "top20pct"), (90, "top10pct"), (95, "top5pct")]:
        thr = np.percentile(kl_error, pct)
        high = (kl_error > thr).astype(int)
        if high.sum() == 0 or high.sum() == high.size:
            results[f"auroc_{label}"] = None
        else:
            results[f"auroc_{label}"] = float(roc_auc_score(high, prior_entropy))

    kt = _stats.kendalltau(prior_entropy, kl_error)
    results["kendall_kl"] = {"tau": float(kt.statistic), "p": float(kt.pvalue)}

    # Precision and recall of the top-k% entropy steps against the top-k% error steps.
    for k_pct in (5, 10):
        n = prior_entropy.size
        k = max(1, int(round(n * k_pct / 100.0)))
        flagged = np.argsort(prior_entropy)[-k:]
        target = set(np.argsort(kl_error)[-k:].tolist())
        hit = sum(1 for i in flagged if int(i) in target)
        results[f"precision_at_top{k_pct}pct"] = float(hit / k)
        results[f"recall_at_top{k_pct}pct"] = float(hit / len(target))

    # Fraction of steps above the alpha-quantile of entropy (gate below 0.5)
    # whose error is below the median.
    for alpha in (0.95,):
        q = np.quantile(prior_entropy, alpha)
        suppressed = prior_entropy > q
        if suppressed.sum() > 0:
            reliable = kl_error < np.median(kl_error)
            results["false_suppression_rate"] = float(
                (suppressed & reliable).sum() / suppressed.sum())
            results["false_suppression_n"] = int(suppressed.sum())
        else:
            results["false_suppression_rate"] = None

    # Confidently-wrong rate: fraction of the top-10% error steps whose entropy
    # is below the median.
    thr90 = np.percentile(kl_error, 90)
    high_err = kl_error > thr90
    if high_err.sum() > 0:
        results["confidently_wrong_rate"] = float(
            (high_err & (prior_entropy < np.median(prior_entropy))).sum()
            / high_err.sum())
    else:
        results["confidently_wrong_rate"] = None

    # Linear fit of entropy on error, with its residual variance.
    if kl_error.std() > 1e-12:
        zeta, intercept = np.polyfit(kl_error, prior_entropy, 1)
        resid = prior_entropy - (zeta * kl_error + intercept)
        ss_tot = float(((prior_entropy - prior_entropy.mean()) ** 2).sum())
        results["linear_fit"] = {
            "zeta": float(zeta),
            "intercept": float(intercept),
            "residual_variance": float(resid.var()),
            "r_squared": float(1.0 - (resid ** 2).sum() / ss_tot) if ss_tot > 0 else None,
        }
    else:
        results["linear_fit"] = None

    results["entropy_stats"] = {
        "mean": float(prior_entropy.mean()),
        "std": float(prior_entropy.std()),
        "min": float(prior_entropy.min()),
        "max": float(prior_entropy.max()),
    }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--logdir",     type=str, required=True)
    parser.add_argument("--output",     type=str, default="./diagnostic_results/entropy_calibration.json")
    parser.add_argument("--n_episodes", type=int, default=20)
    parser.add_argument("--ckpt", type=str, default=None,
                        help="checkpoint file; default <logdir>/latest.pt")
    parser.add_argument("--device",     type=str, default="cuda:0")
    args = parser.parse_args()

    logdir = Path(args.logdir)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"loading agent from {logdir} on {args.device}")
    config, agent, train_envs, eval_envs = load_config_and_agent(
        logdir, args.device, Path(args.ckpt) if args.ckpt else None)

    print(f"rolling out {args.n_episodes} evaluation episodes")
    traj, T = collect_episodes(agent, eval_envs, args.n_episodes, args.device)
    print(f"collected T={T} steps")

    H, KL, R, EP, TIN = measure_entropy_error_pairs(agent, traj, args.device)

    results = compute_diagnostics(H, KL, R)
    results["meta"] = {"logdir": str(logdir), "n_episodes": args.n_episodes, "T_total": int(T),
                       "ckpt": args.ckpt or "latest.pt"}
    results["raw"] = {"prior_entropy": [float(x) for x in H],
                      "kl_error": [float(x) for x in KL],
                      "reward_error": [float(x) for x in R],
                      "episode_id": [int(x) for x in EP],
                      "t": [int(x) for x in TIN]}
    results["n_episodes_in_raw"] = int(len(set(int(x) for x in EP)))

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"saved {out_path}")
    print(f"  Spearman (entropy, KL)        = {results['spearman_kl']['rho']:+.3f}")
    print(f"  Spearman (entropy, reward)    = {results['spearman_reward']['rho']:+.3f}")
    print(f"  AUROC top 20% / 10% / 5%      = {results.get('auroc_top20pct')} / "
          f"{results.get('auroc_top10pct')} / {results.get('auroc_top5pct')}")
    print(f"  confidently-wrong rate        = {results.get('confidently_wrong_rate')}")


if __name__ == "__main__":
    main()
