#!/usr/bin/env bash

# Overnight LeWM-style JEPA sweep.
#
# This script runs a curated grid of training + checkpoint-suite inspection jobs.
# It is intentionally biased toward what has worked best so far:
#   - LeWM/AdaLN predictor
#   - BatchNorm projection after ViT CLS
#   - dense skipped-next latent prediction
#   - MSE + SIGReg, no contrastive
#   - 0.5s+ future gaps via frame_skip >= 15 at 30 FPS
#
# Usage:
#   bash scripts/sweep_lewm_overnight.sh
#
# Optional controls:
#   MAX_RUNS=32 bash scripts/sweep_lewm_overnight.sh
#   EPOCHS=30 BATCH_SIZE=384 bash scripts/sweep_lewm_overnight.sh

set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR" || exit 1

PYTHON="${PYTHON:-.venv/bin/python}"
HDF5_PATH="${HDF5_PATH:-data/jepa_goat_raw.h5}"
FRAME_CACHE_PATH="${FRAME_CACHE_PATH:-data/frame_cache}"
EPISODE_DIR="${EPISODE_DIR:-data/collection_20260609_024838_4561d5e8/episodes/20260609_024942_230b07b2}"
OUT_ROOT="${OUT_ROOT:-outputs/jepa/overnight_lewm}"
INSPECT_ROOT="${INSPECT_ROOT:-outputs/inspect_checkpoint_suite/overnight_lewm}"
LOG_DIR="${LOG_DIR:-outputs/logs}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_FILE:-$LOG_DIR/lewm_sweep_${STAMP}.log}"

# A 20-epoch LeWM run has been taking long enough that 100 full runs is not
# realistic for one night. The default covers only the parameters that look
# worth tuning from the experiments in outputs/: skip gap, history length, LR,
# and SIGReg strength. Raise MAX_RUNS manually to continue into the tail.
MAX_RUNS="${MAX_RUNS:-32}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-256}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
DEVICE="${DEVICE:-auto}"
INSPECT_STRIDE="${INSPECT_STRIDE:-10}"
PRINT_EVERY="${PRINT_EVERY:-10}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"

mkdir -p "$OUT_ROOT" "$INSPECT_ROOT" "$LOG_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "============================================================"
echo "LeWM overnight sweep"
echo "started: $(date)"
echo "root: $ROOT_DIR"
echo "log: $LOG_FILE"
echo "max_runs: $MAX_RUNS"
echo "epochs per run: $EPOCHS"
echo "batch size: $BATCH_SIZE"
echo "skip completed: $SKIP_COMPLETED"
echo "============================================================"

if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: Python executable not found or not executable: $PYTHON"
  exit 1
fi

if [[ ! -f "$HDF5_PATH" ]]; then
  echo "ERROR: HDF5 dataset not found: $HDF5_PATH"
  exit 1
fi

if [[ ! -d "$EPISODE_DIR" ]]; then
  echo "ERROR: inspect episode dir not found: $EPISODE_DIR"
  exit 1
fi

run_index=0
fail_count=0

run_one() {
  local frame_skip="$1"
  local blocks="$2"
  local lr="$3"
  local sigreg="$4"
  local depth="$5"
  local dropout="$6"
  local latent_dim="$7"
  local batch_size="$8"
  local sigreg_on="$9"

  if (( run_index >= MAX_RUNS )); then
    return 1
  fi

  run_index=$((run_index + 1))
  local horizon=$((frame_skip * blocks))
  local lr_tag="${lr//./p}"
  local sig_tag="${sigreg//./p}"
  local drop_tag="${dropout//./p}"
  local name
  name="$(printf "run%03d_lewm_proj_h%d_s%d_b%d_d%d_lr%s_sig%s_drop%s_z%d_%s" \
    "$run_index" "$horizon" "$frame_skip" "$blocks" "$depth" "$lr_tag" "$sig_tag" "$drop_tag" "$latent_dim" "$sigreg_on")"
  local out_dir="$OUT_ROOT/$name"
  local inspect_dir="$INSPECT_ROOT/$name"

  echo
  echo "============================================================"
  echo "RUN $run_index/$MAX_RUNS STARTED: $name"
  echo "time: $(date)"
  echo "frame_skip=$frame_skip blocks=$blocks horizon=$horizon lr=$lr sigreg=$sigreg depth=$depth dropout=$dropout latent_dim=$latent_dim batch=$batch_size sigreg_on=$sigreg_on"
  echo "============================================================"

  local train_status=0
  if [[ "$SKIP_COMPLETED" == "1" && -f "$out_dir/checkpoint_best_pred.pt" ]]; then
    echo "RUN $run_index TRAIN SKIPPED: checkpoint_best_pred.pt already exists"
  else
    "$PYTHON" scripts/train_jepa.py \
      --hdf5-path "$HDF5_PATH" \
      --out-dir "$out_dir" \
      --predictor-type lewm \
      --sample-mode skipped_decoder \
      --horizon "$horizon" \
      --frame-skip "$frame_skip" \
      --predict-frame-blocks "$blocks" \
      --image-size 128 \
      --grayscale \
      --encoder-projection batchnorm \
      --preload-frames \
      --frame-cache-path "$FRAME_CACHE_PATH" \
      --batch-size "$batch_size" \
      --epochs "$EPOCHS" \
      --lr "$lr" \
      --latent-dim "$latent_dim" \
      --vit-depth 4 \
      --vit-heads 4 \
      --predictor-depth "$depth" \
      --dropout "$dropout" \
      --encoder-dropout 0.0 \
      --mse-weight 1 \
      --contrastive-weight 0 \
      --sigreg-weight "$sigreg" \
      --sigreg-on "$sigreg_on" \
      --num-workers "$NUM_WORKERS" \
      --prefetch-factor "$PREFETCH_FACTOR" \
      --device "$DEVICE"
    train_status=$?
  fi
  echo "RUN $run_index TRAIN EXIT: $train_status"

  if [[ $train_status -eq 0 && -f "$out_dir/checkpoint_best_pred.pt" ]]; then
    if [[ "$SKIP_COMPLETED" == "1" && -f "$inspect_dir/summary.json" ]]; then
      echo "RUN $run_index INSPECT SKIPPED: summary.json already exists"
    else
      echo "RUN $run_index INSPECT STARTED: $name"
      "$PYTHON" scripts/inspect_checkpoint_suite.py \
        --run-dir "$out_dir" \
        --episode-dir "$EPISODE_DIR" \
        --stride "$INSPECT_STRIDE" \
        --print-every "$PRINT_EVERY" \
        --device "$DEVICE" \
        --out-dir "$inspect_dir"
      local inspect_status=$?
      echo "RUN $run_index INSPECT EXIT: $inspect_status"
      if [[ $inspect_status -ne 0 ]]; then
        fail_count=$((fail_count + 1))
      fi
    fi
  else
    echo "RUN $run_index INSPECT SKIPPED: missing checkpoint_best_pred.pt or train failed"
    fail_count=$((fail_count + 1))
  fi

  echo "RUN $run_index FINISHED: $name"
  echo "time: $(date)"
  return 0
}

# Ranked queue design from the current outputs/ evidence:
# 1. The LeWM/AdaLN + CLS BatchNorm projection run is the only family that gave
#    strong goal-distance structure plus real action sensitivity.
# 2. Decoder/transition/contrastive variants are intentionally excluded here.
# 3. First 24 runs vary only skip, LR, and SIGReg around the best observed setup.
# 4. Next 8 runs test history length at the best skip. Those are still plausible
#    because action information may need more or less temporal context.
# 5. Later runs are optional tail tests for larger skip, dropout/depth, and
#    whether applying SIGReg to pred_z is dampening action sensitivity.
#
# Best observed family:
#   predictor=lewm, encoder_projection=batchnorm, dense skipped-next,
#   MSE + SIGReg, no contrastive, frame_skip=15, blocks=4.

# Priority 1: core region. These are the only params I strongly trust are worth
# sweeping first.
for frame_skip in 15 20; do
  for lr in 0.0002 0.0003 0.00015; do
    for sigreg in 0.02 0.015 0.01 0.03; do
      run_one "$frame_skip" 4 "$lr" "$sigreg" 5 0.05 128 "$BATCH_SIZE" "all" || break 3
    done
  done
done

# Priority 2: shorter/longer history around the exact 0.5s skip. These complete
# the default MAX_RUNS=32 queue.
for blocks in 3 5; do
  for lr in 0.0002 0.0003; do
    for sigreg in 0.02 0.015; do
      run_one 15 "$blocks" "$lr" "$sigreg" 5 0.05 128 "$BATCH_SIZE" "all" || break 3
    done
  done
done

# Optional tail 1: one harder skip with conservative history. This tests whether
# increasing the gap further improves action dependence without going too far.
for blocks in 3 4; do
  for lr in 0.0002 0.0003; do
    run_one 25 "$blocks" "$lr" 0.02 5 0.05 128 "$BATCH_SIZE" "all" || break 2
  done
done

# Optional tail 2: predictor capacity/dropout. Keep everything else near the
# best run so these are interpretable.
for frame_skip in 15 20; do
  for depth in 4 6; do
    run_one "$frame_skip" 4 0.0002 0.02 "$depth" 0.05 128 "$BATCH_SIZE" "all" || break 2
  done
  for dropout in 0.0 0.1; do
    run_one "$frame_skip" 4 0.0002 0.02 5 "$dropout" 128 "$BATCH_SIZE" "all" || break 2
  done
done

# Optional tail 3: check whether regularizing pred_z is dampening action
# sensitivity.
for frame_skip in 15 20; do
  for lr in 0.0002 0.0003; do
    for sigreg in 0.02 0.015; do
      run_one "$frame_skip" 4 "$lr" "$sigreg" 5 0.05 128 "$BATCH_SIZE" "context_target" || break 3
    done
  done
done

echo
echo "============================================================"
echo "LeWM overnight sweep complete"
echo "finished: $(date)"
echo "attempted_runs: $run_index"
echo "fail_count: $fail_count"
echo "log: $LOG_FILE"
echo "outputs: $OUT_ROOT"
echo "inspects: $INSPECT_ROOT"
echo "============================================================"
