#!/usr/bin/env bash
# Step 5 check (CPU): Model(Net_arch, rd_loss) with AdamW and grad clipping.
# Expected: optimizer=AdamW loss_finite=True params_changed=True grad_norm_le_clip=True
#           nan_batch: params_changed=False
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
import logging.config  # noqa: F401  (utils.get_logger relies on it)
import torch
from hydra import compose, initialize
from omegaconf import open_dict
from model.model import Model, rd_loss
from model.model_arch import Net_arch

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "device=cpu", "dist.gpus=0"])
with open_dict(c):
    c.job_logging_cfg = {"version": 1}
m = Model(c, Net_arch(c), rd_loss, rank=0)

def snapshot():
    return [p.detach().clone() for p in m.net.parameters()]

def changed(before):
    return any(not torch.equal(a, b) for a, b in zip(before, m.net.parameters()))

before = snapshot()
x = torch.rand(2, 3, 256, 256)
m.optimize_parameters(x, x)
norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in m.net.parameters() if p.grad is not None]))
print(f"optimizer={type(m.optimizer).__name__} loss_finite={m.log.loss_v == m.log.loss_v and abs(m.log.loss_v) < 1e9} "
      f"params_changed={changed(before)} grad_norm_le_clip={bool(norm <= c.train.clip_norm + 1e-4)}")

before = snapshot()
bad = torch.rand(2, 3, 256, 256)
bad[0, 0, 0, 0] = float("nan")
m.optimize_parameters(bad, bad)
print(f"nan_batch: params_changed={changed(before)}")
EOF
