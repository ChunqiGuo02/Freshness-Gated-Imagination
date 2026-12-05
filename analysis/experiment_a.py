"""Experiment A: interaction of the per-step gate and the rollout-level controller on Crafter.

    python analysis/experiment_a.py --root logdir/crafter_factorial

--root holds <configuration>/seed_<n>/ for the configurations baseline,
gate_only, rollout_only and full, each run with metrics.jsonl,
train_achievements.jsonl and eval_achievements.jsonl.

Interaction per matched seed: I = (full - rollout_only) - (gate_only - baseline).
Reported with a seed-level bootstrap 95% interval (10,000 resamples) and
one- and two-sided Wilcoxon tests, at the windows [450K, 510K] and
[950K, 1010K]. Standard deviations use ddof=0.
"""
import argparse
import glob
import os

import numpy as np
from scipy import stats

from crafter_score import ACHIEVEMENTS, read_jsonl, score

CONFIGS = ("baseline", "rollout_only", "full", "gate_only")
METRICS = ("return (training episodes)", "score (all training episodes)", "score (evaluation window)")


def windowed_mean(metrics_path, lo, hi, key="episode/score"):
    vals = []
    last = 0
    if not os.path.isfile(metrics_path):
        return None, 0, 0
    for r in read_jsonl(metrics_path):
        st = r.get("step", 0)
        if key in r:
            last = max(last, st)
            if lo <= st <= hi:
                vals.append(r[key])
    if last < hi - 20000 or not vals:
        return None, last, len(vals)
    return float(np.mean(vals)), last, len(vals)


def window_score(eval_ach_path, lo, hi):
    """Official Crafter score over the evaluation episodes in [lo, hi]."""
    if not os.path.isfile(eval_ach_path):
        return None, 0
    eps = []
    for r in read_jsonl(eval_ach_path):
        st = r.get("step", 0)
        if lo <= st <= hi and "achievements" in r:
            eps.append(r["achievements"])
    if not eps:
        return None, 0
    seen = set().union(*[set(e) for e in eps])
    if seen - set(ACHIEVEMENTS):
        print(f"     !! {eval_ach_path}: unexpected achievement keys {sorted(seen - set(ACHIEVEMENTS))}")
    rates = [np.mean([float(e.get(k, 0)) > 0 for e in eps]) for k in ACHIEVEMENTS]
    return float(score(rates)), len(eps)


def benchmark_score(train_ach_path, budget):
    """Official Crafter score under the benchmark protocol: success rates over all
    training episodes collected up to `budget` environment steps.

    Returns (score, number of achievements, number of episodes).
    """
    if not os.path.isfile(train_ach_path):
        return None, 0, 0
    eps = []
    for r in read_jsonl(train_ach_path):
        if r.get("step", 0) <= budget and "achievements" in r:
            eps.append(r["achievements"])
    if not eps:
        return None, 0, 0
    seen = set().union(*[set(e) for e in eps])
    missing = set(ACHIEVEMENTS) - seen
    extra = seen - set(ACHIEVEMENTS)
    assert not missing and not extra, (
        f"{train_ach_path}: achievement keys differ from Crafter's 22. "
        f"missing={sorted(missing)} unexpected={sorted(extra)}")
    # An achievement that is never unlocked contributes a rate of 0.
    rates = [np.mean([float(e.get(k, 0)) > 0 for e in eps]) for k in ACHIEVEMENTS]
    return float(score(rates)), len(ACHIEVEMENTS), len(eps)


def load_runs(root, win=(450000, 510000)):
    """dict[configuration][seed] = (return, benchmark score up to win[1], score in the window)."""
    out = {a: {} for a in CONFIGS}
    for a in CONFIGS:
        for d in sorted(glob.glob(os.path.join(root, a, "seed_*"))):
            s = int(d.rsplit("_", 1)[1])
            ret, _, _ = windowed_mean(os.path.join(d, "metrics.jsonl"), *win)
            can, K, _ = benchmark_score(os.path.join(d, "train_achievements.jsonl"), win[1])
            if can is not None and K != 22:
                print(f"     !! {a}/seed_{s}: score computed over K={K} achievements instead of 22; dropped")
                can = None
            off, _ = window_score(os.path.join(d, "eval_achievements.jsonl"), *win)
            if ret is not None:
                out[a][s] = (ret, can, off)
    return out


def interaction(runs, metric_idx=0):
    seeds = sorted(set.intersection(*[set(runs[a].keys()) for a in CONFIGS]))
    I = {}
    for s in seeds:
        B, R, F, G = [runs[a][s][metric_idx] for a in CONFIGS]
        if None in (B, R, F, G):
            continue
        I[s] = (F - R) - (G - B)
    return I


def summarize(I, label):
    if not I:
        print(f"  [{label}] no complete seeds")
        return
    v = np.array([I[s] for s in sorted(I)])
    n = len(v)
    rng = np.random.default_rng(0)
    boots = [rng.choice(v, n, replace=True).mean() for _ in range(10000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p1 = stats.wilcoxon(v, alternative="greater").pvalue if n >= 5 else float("nan")
    p2 = stats.wilcoxon(v).pvalue if n >= 5 else float("nan")
    print(f"  [{label}] n={n} per-seed I: {np.round(v, 2).tolist()}")
    print(f"           mean I={v.mean():+.3f}  bootstrap95=[{lo:+.2f},{hi:+.2f}]  sign: {int((v > 0).sum())}/{n} positive  Wilcoxon(I>0) p={p1:.3f}  two-sided p={p2:.3f}")
    if lo > 0:
        decision = "superadditivity supported"
    elif hi < 0:
        decision = "interaction negative"
    else:
        decision = "no detectable interaction"
    print(f"           decision: {decision}")


def config_table(runs, label):
    print(f"  [{label}] configuration means (ddof=0):")
    for a in CONFIGS:
        vals = list(runs[a].values())
        if not vals:
            continue
        rs = [v[0] for v in vals]
        line = f"     {a:12s} return {np.mean(rs):.3f} +- {np.std(rs):.3f} (n={len(rs)})"
        for idx, name in ((1, "benchmark"), (2, "window")):
            xs = [v[idx] for v in vals if len(v) > idx and v[idx] is not None]
            if xs:
                line += f"  {name} score {np.mean(xs):.3f} +- {np.std(xs):.3f} (n={len(xs)})"
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--win", nargs=2, type=int, default=[450000, 510000])
    ap.add_argument("--win1m", nargs=2, type=int, default=[950000, 1010000])
    a = ap.parse_args()
    for win, lab in ((tuple(a.win), "500K"), (tuple(a.win1m), "1M")):
        c = load_runs(a.root, win=win)
        print(f"== window {lab} {win}")
        config_table(c, lab)
        for idx, name in enumerate(METRICS):
            if any(len(v) > idx and v[idx] is not None for cfg in c.values() for v in cfg.values()):
                summarize(interaction(c, idx), f"{lab} {name}")


if __name__ == "__main__":
    main()
