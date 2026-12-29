#!/usr/bin/env bash
# Resume the OpenImages+Flickr2W preparation and start the gpu_small training run only if preparation succeeds.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

if [ -d "$HOME/.local/aria2/bin" ]; then
    export PATH="$HOME/.local/aria2/bin:$PATH"
fi

RUNS="${RUNS:-$HOME/runs}"
NAME="${NAME:-mass_gpu_small_10x256_openimages20k}"
CHKPT="${CHKPT:-$RUNS/chkpt_10x256_openimages20k}"
TS=$(date +%Y-%m-%d_%H-%M-%S)
PREP_LOG="logs/${TS}_prepare_openimages20k.log"
TRAIN_LOG="logs/${TS}_${NAME}.log"

mkdir -p "$RUNS" "$CHKPT" logs

OI_IMAGES="${OI_IMAGES:-20000}" WORKERS="${WORKERS:-64}" PYTHONUNBUFFERED=1 \
    bash scripts/prepare_openimages_flickr2w.sh 2>&1 | tee "$PREP_LOG"

echo "Data preparation complete; starting training. Prep log: $PREP_LOG; train log: $TRAIN_LOG"

STATE="${RESUME_STATE:-}"
if [ -z "$STATE" ] && [ "${FRESH:-0}" != "1" ]; then
    STATE=$(ls -t "$CHKPT"/*.state 2>/dev/null | head -1 || true)
fi
TRAIN_ARGS=()
if [ -n "$STATE" ]; then
    echo "Resuming training from $STATE"
    TRAIN_ARGS=(load.resume_state_path="$STATE")
else
    echo "Starting a new training run"
fi

PYTHONUNBUFFERED=1 python -u trainer.py job=gpu_small \
    name="$NAME" working_dir="$RUNS" \
    log.chkpt_dir="$CHKPT" \
    "${TRAIN_ARGS[@]}" \
    2>&1 | tee "$TRAIN_LOG"
