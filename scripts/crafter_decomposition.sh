#!/bin/bash
# Experiment B: seven configurations on Crafter, 1M steps. One run per call:
#   bash scripts/crafter_decomposition.sh <configuration> <seed>
# U/P: uniform or policy-weighted resampling. R/C: row-resampled or context-aligned.
#   U-C  U-R  P-C  P-R   replay variants, gate off, horizon set by the scheduler
#   h20                  DreamerV3 with the horizon fixed at 20
#   base15               DreamerV3 (horizon 15)
#   full-C               gate on, policy-weighted context-aligned replay
set -euo pipefail
CONFIG=$1; SEED=$2
ROLLOUT="freshness.entropy_trunc_enabled=false"
case $CONFIG in
  U-C)    OV="$ROLLOUT freshness.pw_mode=uniform freshness.pw_align=true" ;;
  U-R)    OV="$ROLLOUT freshness.pw_mode=uniform" ;;
  P-C)    OV="$ROLLOUT freshness.pw_align=true" ;;
  P-R)    OV="$ROLLOUT" ;;
  h20)    OV="freshness.enabled=false model.imag_horizon=20" ;;
  base15) OV="freshness.enabled=false" ;;
  full-C) OV="freshness.entropy_trunc_enabled=true freshness.entropy_trunc_quantile=0.95 freshness.pw_align=true" ;;
  *) echo "unknown configuration: $CONFIG" >&2; exit 1 ;;
esac
python freshness_trainer.py env=crafter model.rep_loss=dreamer model.compile=false $OV \
    trainer.steps=1010000 seed=$SEED logdir=logdir/crafter_decomposition/$CONFIG/seed_$SEED
