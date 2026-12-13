#!/usr/bin/env bash
# Light check (tiny Linear net): Model.save_best keeps files for the 3 lowest test losses,
# deletes the one that drops out, and ignores NaN.
# Losses by epoch: 0:5.0 1:4.0 2:6.0 3:3.0 4:3.5 5:nan 6:7.0 -> keep epochs 3, 4, 1.
# Expected: kept_files=['t_best_epoch1.pt', 't_best_epoch3.pt', 't_best_epoch4.pt'] best_losses=[3.0, 3.5, 4.0]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=claude_temp/save_best
rm -rf "$OUT"; mkdir -p "$OUT"

.venv/bin/python - "$OUT" <<'EOF'
import os, sys
import torch
from hydra import compose, initialize
from omegaconf import open_dict
from model.model import Model

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "device=cpu", "dist.gpus=0", "train.compile=false",
                                      "name=t", f"log.chkpt_dir={sys.argv[1]}"])
with open_dict(c):
    c.job_logging_cfg = {"version": 1}
m = Model(c, torch.nn.Linear(4, 4), None, rank=0)
for epoch, loss in enumerate([5.0, 4.0, 6.0, 3.0, 3.5, float("nan"), 7.0]):
    m.epoch = epoch
    m.save_best(loss)
print(f"kept_files={sorted(os.listdir(sys.argv[1]))} best_losses={[l for l, _ in m.best]}")
EOF
