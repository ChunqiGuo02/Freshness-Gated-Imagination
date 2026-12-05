#!/bin/bash
# Experiment A: 2x2 factorial of the per-step gate and the rollout-level controller
# on Crafter, 1M steps. One run per call:
#   bash scripts/crafter_factorial.sh <baseline|gate_only|rollout_only|full> <seed>
set -euo pipefail
CONFIG=$1; SEED=$2
GATE="freshness.entropy_trunc_enabled=true freshness.entropy_trunc_quantile=0.95"
case $CONFIG in
  baseline)     OV="freshness.enabled=false" ;;
  # Two equal levels pin the horizon at 15.
  gate_only)    OV="$GATE freshness.adaptive_k_enabled=false freshness.pw_enabled=false freshness.horizons=[15,15]" ;;
  rollout_only) OV="freshness.entropy_trunc_enabled=false" ;;
  full)         OV="$GATE" ;;
  *) echo "unknown configuration: $CONFIG" >&2; exit 1 ;;
esac
python freshness_trainer.py env=crafter model.rep_loss=dreamer model.compile=false $OV \
    trainer.steps=1010000 seed=$SEED logdir=logdir/crafter_factorial/$CONFIG/seed_$SEED
