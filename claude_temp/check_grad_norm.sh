#!/usr/bin/env bash
# Model records the pre-clip gradient norm; train_model logs it as grad_norm.
# Expected: grad_norm_matches_manual=True above_clip=True
#           logged_names=['grad_norm', 'lr', 'skipped_steps', 'train_loss']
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
    c = compose("default", overrides=["working_dir=.", "device=cpu", "dist.gpus=0", "log.summary_interval=1"])
with open_dict(c):
    c.job_logging_cfg = {"version": 1}
torch.manual_seed(0)
m = Model(c, Net_arch(c), rd_loss, rank=0)
x = torch.rand(2, 3, 256, 256)

# Manual pre-clip norm on the same batch: same weights and same noise seed.
torch.manual_seed(1)
m.optimizer.zero_grad()
rd_loss(m.net(x), x).backward()
manual = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in m.net.parameters() if p.grad is not None])).item()
torch.manual_seed(1)
m.optimize_parameters(x, x)
print(f"grad_norm_matches_manual={abs(m.log.grad_norm - manual) <= 1e-3 * manual} above_clip={m.log.grad_norm > c.train.clip_norm}")

class Writer:
    calls = []
    def logging_with_step(self, value, step, name):
        self.calls.append(name)
w = Writer()
train_model(c, m, [(x, x)], w)
print("logged_names=" + str(sorted(set(w.calls))))
EOF
