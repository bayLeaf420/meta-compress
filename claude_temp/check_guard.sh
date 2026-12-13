#!/usr/bin/env bash
# train_model no longer stops on a large loss, but still stops on NaN.
# Expected: large_loss_ok=True loss_above_1e8=True
#           nan_loss_raises=True skipped_steps=1
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
import torch
from hydra import compose, initialize
from omegaconf import open_dict
from model.model import Model, rd_loss
from model.model_arch import Net_arch
from utils.train_model import train_model

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "device=cpu", "dist.gpus=0"])
with open_dict(c):
    c.job_logging_cfg = {"version": 1}
torch.manual_seed(0)
m = Model(c, Net_arch(c), rd_loss, rank=0)

x = torch.rand(2, 3, 256, 256)
ok = True
try:
    train_model(c, m, [(x, x)], None)  # fresh model: loss ~1e9, used to trip the old 1e8 guard
except Exception:
    ok = False
first = m.log.loss_v  # loss of that step (before the optimizer update changes it)
print(f"large_loss_ok={ok} loss_above_1e8={first > 1e8}")

bad = x.clone(); bad[0, 0, 0, 0] = float("nan")
raised = False
try:
    train_model(c, m, [(bad, bad)], None)
except Exception as e:
    raised = "Loss exploded" in str(e)
print(f"nan_loss_raises={raised} skipped_steps={m.log.skipped_steps}")
EOF
