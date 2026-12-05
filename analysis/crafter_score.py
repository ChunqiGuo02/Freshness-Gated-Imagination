"""Crafter metrics from the per-episode logs written by the trainer.

The official Crafter score is exp(mean_k ln(1 + 100 * s_k)) - 1, where s_k is
the fraction of episodes that unlock achievement k.
"""
import json
import math
import os

ACHIEVEMENTS = (
    "collect_coal", "collect_diamond", "collect_drink", "collect_iron", "collect_sapling", "collect_stone",
    "collect_wood", "defeat_skeleton", "defeat_zombie", "eat_cow", "eat_plant", "make_iron_pickaxe",
    "make_iron_sword", "make_stone_pickaxe", "make_stone_sword", "make_wood_pickaxe", "make_wood_sword",
    "place_furnace", "place_plant", "place_stone", "place_table", "wake_up",
)


def read_jsonl(path):
    """Records of a JSONL file. Blank and malformed lines are skipped; a missing file gives []."""
    records = []
    if not path or not os.path.isfile(path):
        return records
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    records.append(obj)
    except OSError:
        return []
    return records


def score(rates):
    """Official Crafter score from success rates given as fractions in [0, 1]."""
    logs = [math.log(1.0 + 100.0 * s) for s in rates]
    return math.exp(sum(logs) / len(logs)) - 1.0


def _number(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _step(value):
    out = _number(value)
    if out is None:
        return None
    return int(round(out))


def _success_rates(episodes):
    # The achievement set is the union of the keys seen in these episodes.
    keys = set()
    parsed = []
    for rec in episodes:
        ach = rec.get("achievements")
        if not isinstance(ach, dict):
            continue
        flags = {}
        for k, v in ach.items():
            fv = _number(v)
            if fv is None:
                continue
            flags[str(k)] = 1 if fv > 0 else 0
        if flags:
            parsed.append(flags)
            keys.update(flags.keys())

    n = len(parsed)
    rates = {}
    if n == 0:
        return rates, 0
    for k in sorted(keys):
        unlocked = sum(1 for flags in parsed if flags.get(k, 0) > 0)
        rates[k] = unlocked / n
    return rates, n


def _windowed_return(episodes, metrics_records, lo, hi):
    primary = []
    for rec in episodes:
        val = _number(rec.get("eval_return"))
        if val is not None:
            primary.append(val)
    if primary:
        return sum(primary) / len(primary)

    # Runs without per-episode returns: fall back to the logged evaluation scalars.
    fallback = []
    for rec in metrics_records:
        step = _step(rec.get("step"))
        if step is None or not (lo <= step <= hi):
            continue
        for key in ("episode/eval_score", "episode/eval_return", "eval_return"):
            if key in rec:
                val = _number(rec.get(key))
                if val is not None:
                    fallback.append(val)
                break
    if fallback:
        return sum(fallback) / len(fallback)
    return None


def evaluation_window(logdir, target, window):
    """Mean evaluation return and official score of one run over [target - window, target]."""
    ach_records = read_jsonl(os.path.join(logdir, "eval_achievements.jsonl"))
    met_records = read_jsonl(os.path.join(logdir, "metrics.jsonl"))
    lo, hi = target - window, target

    steps = [s for s in (_step(r.get("step")) for r in ach_records + met_records) if s is not None]
    max_step = max(steps) if steps else None

    episodes = []
    for rec in ach_records:
        step = _step(rec.get("step"))
        if step is None:
            continue
        if lo <= step <= hi:
            episodes.append(rec)
    rates, n = _success_rates(episodes)

    return {
        "logdir": os.path.abspath(logdir),
        "partial_window": max_step is not None and max_step < hi,
        "n_episodes": n,
        "n_achievements": len(rates),
        "crafter_score": score(rates.values()) if n > 0 else None,
        "mean_return": _windowed_return(episodes, met_records, lo, hi),
    }
