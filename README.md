# Freshness-Gated Imagination

Codebase(v1.0) for **Freshness-Gated Imagination: Hierarchical Trust for World Models** (NeurIPS 2026).

FGI is a trust layer for latent world models. A rollout-level controller adapts the imagination horizon, the replay distribution and the number of world-model updates. A per-step path-trust weight, read from the entropy of the RSSM one-step prior, scales each imagined step of the actor and critic losses. The layer attaches to DreamerV3 through quantities the model already computes and leaves its architecture and learning targets unchanged.

## Installation

```bash
conda create -n fgi python=3.10
conda activate fgi
pip install -r requirements.txt
```

MuJoCo, dm_control and Crafter need a working GL or EGL stack. Every run fits on a single GPU.

## Code structure

| Path | Content |
|------|---------|
| `freshness_trainer.py` | Training entry point; attaches both trust levels to the agent |
| `r2dreamer/freshness/` | Freshness signal, horizon scheduler, extra-update schedule, policy-weighted replay |
| `r2dreamer/dreamer.py` | Agent; `_imagine_adaptive` computes the per-step gate and the path-trust mask |
| `r2dreamer/configs/configs.yaml` | All FGI options, under `freshness:` |
| `scripts/` | One launch script per experiment, and the calibration probe |
| `patches/` | Per-step gate for DMWM |
| `analysis/` | Paired contrasts and decision rules for the two Crafter experiments |
| `tests/` | Unit tests for the two replay variants |

## Training

```bash
# DreamerV3 baseline
python freshness_trainer.py env=crafter model.rep_loss=dreamer model.compile=false \
    freshness.enabled=false seed=0

# Full FGI
python freshness_trainer.py env=crafter model.rep_loss=dreamer model.compile=false \
    freshness.entropy_trunc_enabled=true freshness.entropy_trunc_quantile=0.95 seed=0
```

Each run writes `metrics.jsonl`, per-episode Crafter achievements and `freshness_log.json` to its log directory.

## Reproducing the experiments

Experiment A, Crafter: 2x2 factorial of the per-step gate and the rollout-level controller (10 seeds, 1M steps):

```bash
bash scripts/crafter_factorial.sh <baseline|gate_only|rollout_only|full> <seed>
python analysis/experiment_a.py --root logdir/crafter_factorial
```

Experiment B, Crafter: seven configurations that separate horizon, resampling, policy weighting, context alignment and the gate (10 seeds, 1M steps). `U`/`P` is uniform or policy-weighted resampling, `R`/`C` is row-resampled or context-aligned replay:

```bash
bash scripts/crafter_decomposition.sh <U-C|U-R|P-C|P-R|h20|base15|full-C> <seed>
python analysis/experiment_b.py --root logdir/crafter_decomposition
```

Atari 100k (26 games, 5 seeds):

```bash
bash scripts/atari100k.sh <baseline|rollout_only|full|horizon_pinned> <game> <seed>
```

Proprioceptive DMC (6 tasks, 5 seeds, 500K steps):

```bash
bash scripts/dmc_proprio.sh <baseline|full> <task> <seed>
```

## FGI on DMWM

`patches/dmwm_fgi.patch` adds the per-step gate to the actor loss of the [official DMWM implementation](https://github.com/news-vt/DMWM) (Wang et al., 2025), as in the appendix experiment on a second RSSM world model. Apply it from the root of a DMWM checkout and train with the gate switched on:

```bash
git apply <fgi_dir>/patches/dmwm_fgi.patch
python main.py --fgi-gate --fgi-quantile 0.95 --fgi-temperature 1.0 <DMWM arguments>
```

## Diagnostics

The calibration probe reads a run directory and, optionally, one of its checkpoints.

```bash
# Does the prior entropy rank the realized one-step error?
python scripts/diagnostic_entropy_calibration.py --logdir <run_dir> --ckpt <run_dir>/ckpt_1000000.pt \
    --n_episodes 20 --output calibration.json
```

## Tests

```bash
python -m pytest tests
```

## Acknowledgements

The DreamerV3 backbone is the [R2-Dreamer](https://github.com/NM512/r2dreamer) PyTorch codebase, run with its DreamerV3 objective. Its license is kept in `r2dreamer/LICENSE`.

## Citation

```bibtex
@inproceedings{guo2026fgi,
  title     = {Freshness-Gated Imagination: Hierarchical Trust for World Models},
  author    = {Chunqi Guo},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026}
}
```

## License

MIT. See `LICENSE`.
