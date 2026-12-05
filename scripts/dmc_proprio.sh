#!/bin/bash
# Proprioceptive DMC, 500K steps. One run per call:
#   bash scripts/dmc_proprio.sh <baseline|full> <task> <seed>
# Tasks: walker_walk cheetah_run hopper_hop quadruped_walk finger_turn_hard reacher_hard
set -euo pipefail
CONFIG=$1; TASK=$2; SEED=$3
case $CONFIG in
  baseline) OV="freshness.enabled=false" ;;
  full)     OV="freshness.entropy_trunc_enabled=true freshness.entropy_trunc_quantile=0.95" ;;
  *) echo "unknown configuration: $CONFIG" >&2; exit 1 ;;
esac
python freshness_trainer.py env=dmc_proprio env.task=dmc_$TASK model.rep_loss=dreamer model.compile=false $OV \
    seed=$SEED logdir=logdir/dmc_proprio/$CONFIG/$TASK/seed_$SEED
