#!/usr/bin/env bash
# Light check (tiny Linear net): after three save_training_state calls only the newest
# .state of this run remains; .pt files and other runs' .state files are untouched.
# Expected: files=['other_5.state', 't_100.pt', 't_300.state'] newest_loads_step=300
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=claude_temp/latest_state
rm -rf "$OUT"; mkdir -p "$OUT"
touch "$OUT/other_5.state" "$OUT/t_100.pt"   # another run's state, and a weights file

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
for step in (100, 200, 300):
    m.step = step
    m.save_training_state()
s = torch.load(os.path.join(sys.argv[1], "t_300.state"))
print(f"files={sorted(os.listdir(sys.argv[1]))} newest_loads_step={s['step']}")
EOF
