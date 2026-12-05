#!/bin/bash
# Atari 100k (26 games, 5 seeds), four configurations. One run per call:
#   bash scripts/atari100k.sh <baseline|rollout_only|full|horizon_pinned> <game> <seed>
# Games: alien amidar assault asterix bank_heist battle_zone boxing breakout chopper_command
#   crazy_climber demon_attack freeway frostbite gopher hero jamesbond kangaroo krull
#   kung_fu_master ms_pacman pong private_eye qbert road_runner seaquest up_n_down
set -euo pipefail
CONFIG=$1; GAME=$2; SEED=$3
case $CONFIG in
  baseline)       OV="freshness.enabled=false" ;;
  rollout_only)   OV="freshness.entropy_trunc_enabled=false freshness.pw_align=true" ;;
  full)           OV="freshness.entropy_trunc_enabled=true freshness.entropy_trunc_quantile=0.95 freshness.pw_align=true" ;;
  # Two equal levels pin the horizon at 20.
  horizon_pinned) OV="freshness.entropy_trunc_enabled=false freshness.pw_align=true freshness.horizons=[20,20]" ;;
  *) echo "unknown configuration: $CONFIG" >&2; exit 1 ;;
esac
python freshness_trainer.py env=atari100k env.task=atari_$GAME model.rep_loss=dreamer model.compile=false \
    buffer.max_size=4.2e5 +env.eval_env_num=10 env.eval_episode_num=100 trainer.eval_every=1e5 $OV \
    trainer.steps=410000 seed=$SEED logdir=logdir/atari100k/$CONFIG/$GAME/seed_$SEED
