"""Experiment B: decomposition of the rollout-level gain on Crafter.

    python analysis/experiment_b.py --root logdir/crafter_decomposition --out experiment_b

--root holds <configuration>/seed_<n>/ with eval_achievements.jsonl and
metrics.jsonl for the configurations

  U-C     uniform resampling, context-aligned
  U-R     uniform resampling, row-resampled
  P-C     policy-weighted resampling, context-aligned
  P-R     policy-weighted resampling, row-resampled
  h20     horizon fixed at 20, no resampling, gate off
  full-C  per-step gate (quantile 0.95) on P-C
  base15  DreamerV3, horizon 15

Windows: primary [950K, 1M], secondary [450K, 500K], both read from the same runs.
Metrics: primary, mean evaluation return in the window; secondary, official Crafter score.
Analysis: per-seed paired contrasts, seed-level bootstrap 95% intervals (10,000
resamples), paired Wilcoxon tests (one-sided in the predicted direction and
two-sided), and the decision rules applied to the primary metric and window.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from crafter_score import evaluation_window

try:
    from scipy import stats as _st
except Exception:  # pragma: no cover
    _st = None

CONFIGS = ["U-C", "U-R", "P-C", "P-R", "h20", "full-C", "base15"]
WINDOWS = {"1M": 1_000_000, "500K": 500_000}
METRICS = {"return": "mean_return", "score": "crafter_score"}
SQUARE = ["U-C", "U-R", "P-C", "P-R"]
# name -> (plus configurations, minus configurations, role, predicted sign; 0 = no prediction)
CONTRASTS = {
    "policy_weighting":          (["P-C"], ["U-C"], "primary", +1),
    "per_step_gate":             (["full-C"], ["P-C"], "primary", +1),
    "context_alignment":         (["U-R"], ["U-C"], "secondary", +1),
    "replay_interaction":        (["P-R", "U-C"], ["P-C", "U-R"], "secondary", 0),
    "resampling_itself":         (["U-C"], ["h20"], "secondary", 0),
    "rollout_level_total":       (["P-R"], ["h20"], "secondary", +1),
    "horizon":                   (["h20"], ["base15"], "secondary", +1),
    "rollout_level_replication": (["P-R"], ["base15"], "secondary", +1),
}
N_BOOT = 10_000
SEED = 20260825


def load_config(config_dir: Path, target: int):
    logdirs = sorted(glob.glob(str(config_dir / "seed_*")))
    if not logdirs:
        return None
    return [evaluation_window(d, target, 50000) for d in logdirs]


def per_seed(runs: list, key: str) -> dict:
    d = {}
    for r in runs:
        seed = Path(r["logdir"]).name
        if r.get("partial_window"):
            print(f"  WARN partial window: {r['logdir']}")
        if int(r.get("n_achievements", 22)) != 22:
            print(f"  WARN K={r.get('n_achievements')} != 22: {r['logdir']}")
        d[seed] = float(r[key])
    return d


def contrast_vec(vals: dict, plus: list, minus: list):
    configs = plus + minus
    if any(c not in vals for c in configs):
        return None, None
    seeds = sorted(set.intersection(*[set(vals[c]) for c in configs]))
    if len(seeds) < 3:
        return None, None
    v = np.array([sum(vals[c][s] for c in plus) - sum(vals[c][s] for c in minus) for s in seeds])
    return seeds, v


def boot_ci(v: np.ndarray, rng) -> tuple:
    idx = rng.integers(0, len(v), size=(N_BOOT, len(v)))
    m = v[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wilcoxon(v: np.ndarray, sign: int) -> dict:
    if _st is None or np.allclose(v, 0):
        return {"note": "scipy unavailable or all-zero differences"}
    out = {"p_two_sided": float(_st.wilcoxon(v).pvalue)}
    if sign:
        alt = "greater" if sign > 0 else "less"
        out["p_one_sided"] = float(_st.wilcoxon(v, alternative=alt).pvalue)
    return out


def ols_2x2(vals: dict):
    if any(c not in vals for c in SQUARE):
        return None
    seeds = sorted(set.intersection(*[set(vals[c]) for c in SQUARE]))
    if len(seeds) < 3:
        return None
    rows, y = [], []
    for si, s in enumerate(seeds):
        for c in SQUARE:
            P = 1.0 if c.startswith("P") else 0.0
            R = 1.0 if c.endswith("R") else 0.0
            x = [1.0, P, R, P * R] + [1.0 if k == si else 0.0 for k in range(1, len(seeds))]
            rows.append(x)
            y.append(vals[c][s])
    X, y = np.array(rows), np.array(y)
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    dof = len(y) - rank
    sigma = float(np.sqrt(((y - X @ beta) ** 2).sum() / dof)) if dof > 0 else None
    return {"beta_P_at_aligned": float(beta[1]), "beta_R_at_uniform": float(beta[2]),
            "gamma_PxR": float(beta[3]), "resid_sigma": sigma, "dof": int(dof), "n_seeds": len(seeds),
            "note": "seed-blocked saturated 2x2: coefficients equal the paired contrasts by construction"}


def decide(res: dict) -> list:
    """Decision rules, evaluated on the primary metric (return) and window (1M)."""
    g = res.get

    def contains0(r):
        return r is None or (r["ci"][0] <= 0 <= r["ci"][1])

    out = []
    tot, rep = g("rollout_level_total"), g("rollout_level_replication")
    pol, ali, hor = g("policy_weighting"), g("context_alignment"), g("horizon")
    if pol is None and ali is None:
        out.append("replay 2x2 incomplete: no decision")
    elif tot is not None and rep is not None and contains0(tot) and contains0(rep):
        out.append("(0) rollout-level gain not reproduced in these runs: no decomposition claim")
    elif (hor is not None and rep is not None and rep["mean"] > 0
          and hor["ci"][0] > 0.5 * rep["mean"] and contains0(pol) and contains0(ali)):
        out.append("(a) gain attributed to the longer imagination horizon (H=20)")
    elif pol is not None and pol["ci"][0] > 0 and (ali is None or pol["mean"] >= ali["mean"]):
        out.append("(b) gain attributed to policy-weighted replay (P-C minus U-C > 0)")
    elif ali is not None and ali["ci"][0] > 0 and contains0(pol):
        out.append("(c) gain attributed to context alignment (U-R minus U-C > 0)")
    elif pol is not None and ali is not None and pol["ci"][0] > 0 and ali["ci"][0] > 0:
        out.append("(d) mixed: policy weighting and context alignment both exclude zero")
    else:
        out.append("(d') inconclusive at this n: primary intervals contain zero; "
                   "report point estimates and intervals without adding seeds")
    gate = g("per_step_gate")
    if gate is not None:
        if gate["ci"][0] > 0:
            out.append("per-step gate on aligned replay: supported (interval lower bound > 0)")
        else:
            out.append("per-step gate on aligned replay: not supported (interval includes or is below 0)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True,
                    help="directory with one subdirectory per configuration, each holding seed_* run directories")
    ap.add_argument("--out", type=Path, default=Path("experiment_b"))
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)

    results = {"windows": {}}
    for wname, target in WINDOWS.items():
        vals = {m: {} for m in METRICS}
        for config in CONFIGS:
            runs = load_config(a.root / config, target)
            if runs is None:
                print(f"[{wname}] {config}: MISSING ({a.root / config})")
                continue
            for m, key in METRICS.items():
                vals[m][config] = per_seed(runs, key)
            print(f"[{wname}] {config}: n={len(vals['return'][config])}")
        wres = {}
        for m in METRICS:
            mres = {}
            for name, (plus, minus, role, sign) in CONTRASTS.items():
                seeds, v = contrast_vec(vals[m], plus, minus)
                if v is None:
                    continue
                lo, hi = boot_ci(v, rng)
                mres[name] = {"role": role, "n": len(seeds), "mean": float(v.mean()), "ci": [lo, hi],
                              "positive": int((v > 0).sum()),
                              "per_seed": {s: float(x) for s, x in zip(seeds, v)}, **wilcoxon(v, sign)}
            wres[m] = {"contrasts": mres, "ols_2x2": ols_2x2(vals[m]),
                       "config_means": {c: float(np.mean(list(v.values()))) for c, v in vals[m].items()}}
        wres["decision_on_return"] = decide(wres["return"]["contrasts"])
        results["windows"][wname] = wres

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    for wname, wres in results["windows"].items():
        print(f"\n=== window {wname} ===")
        for m in METRICS:
            print(f" [{m}] configuration means: " + ", ".join(f"{c}={v:.3f}" for c, v in wres[m]["config_means"].items()))
            for name, r in wres[m]["contrasts"].items():
                p1, p2 = r.get("p_one_sided"), r.get("p_two_sided")
                line = (f"   {name:26s} ({r['role']:9s}) n={r['n']:2d} mean={r['mean']:+.3f} "
                        f"CI95=[{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] pos={r['positive']}/{r['n']}")
                if p1 is not None:
                    line += f" p1={p1:.3f}"
                if p2 is not None:
                    line += f" p2={p2:.3f}"
                print(line)
        print(" DECISION (return):")
        for d in wres["decision_on_return"]:
            print("   " + d)


if __name__ == "__main__":
    main()
