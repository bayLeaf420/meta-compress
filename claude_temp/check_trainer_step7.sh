#!/usr/bin/env bash
# Step 7 check (CPU, ~30 s): trainer.py runs one epoch end to end on a
# 2-image manifest (1 train, 1 test), with no MNIST download, and saves a checkpoint.
# Expected: mnist_mentions=0
#           Saved network checkpoint to: claude_temp/trainer_step7/chkpt/dmci_intra_4.pt
#           Saved training state to: claude_temp/trainer_step7/chkpt/dmci_intra_4.state
#           Test Loss <finite number> at (epoch: 1 / step: 4)
#           End of Train
#           checkpoint files: dmci_intra_4.pt dmci_intra_4.state
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=claude_temp/trainer_step7
rm -rf "$OUT"; mkdir -p "$OUT"
head -n 2 inputs/manifest.jsonl > "$OUT/manifest.jsonl"

.venv/bin/python trainer.py working_dir="$OUT" device=cpu dist.gpus=0 random_seed=0 \
    data.manifest="$OUT/manifest.jsonl" data.root=inputs \
    train.batch_size=2 train.num_workers=0 test.batch_size=2 test.num_workers=0 \
    num_epoch=0 log.use_wandb=false log.chkpt_dir="$OUT/chkpt" > "$OUT/run.txt" 2>&1 || true

echo "mnist_mentions=$(grep -ci mnist "$OUT/run.txt" || true)"
grep -o "Saved network checkpoint.*\|Saved training state.*\|Test Loss.*\|End of Train" "$OUT/run.txt" || true
grep -m1 -o "Error.*\|[A-Za-z]*Error: .*" "$OUT/run.txt" || true
echo "checkpoint files: $(ls "$OUT/chkpt" | tr '\n' ' ')"
