#!/usr/bin/env bash
# train_model logs each entry of model.log.terms as train_terms/<name>, at the same step as train_loss.
# Expected: logged={'grad_norm': 1, 'lr': 0, 'skipped_steps': 1, 'train_loss': 1, 'train_terms/bpp': 1, 'train_terms/distortion_bpp': 1}
#           terms={'train_terms/bpp': 0.5, 'train_terms/distortion_bpp': 3.0}
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
import math
import torch
import torch.nn as nn
from hydra import compose, initialize
from omegaconf import open_dict
from model.model import Model, rd_loss, rd_terms
from utils.train_model import train_model

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "device=cpu", "dist.gpus=0", "train.compile=false", "log.summary_interval=1"])
with open_dict(c):
    c.job_logging_cfg = {"version": 1}

class Stub(nn.Module):
    """Returns Net_arch's dict with fixed mse and bpp; w only gives the optimizer a parameter."""
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))
    def forward(self, x):
        B = x.size(0)
        mse = torch.full((B,), 3 * 4 / (2 * math.pi * math.e) / 255**2) + 0 * self.w
        return {"mse": mse, "bpp": torch.full((B,), 0.5) + 0 * self.w, "lambdas": torch.full((B,), 100.0)}

class Writer:
    """Records (name, step, value) instead of sending to wandb."""
    calls = []
    def logging_with_step(self, value, step, name):
        self.calls.append((name, step, value))

x = torch.rand(2, 3, 8, 8)
m = Model(c, Stub(), rd_loss, rank=0, terms_f=rd_terms)
w = Writer()
train_model(c, m, [(x, x)], w)
step1 = {n: s for n, s, _ in w.calls}
print("logged=" + str(dict(sorted(step1.items()))))
print("terms=" + str({n: round(v, 4) for n, _, v in w.calls if n.startswith("train_terms/")}))
EOF
