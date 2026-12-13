#!/usr/bin/env bash
# rd_terms gives bpp and the residual's Gaussian codelength; Model stores them on log.terms.
# A stub net fixes per-channel 8-bit variance at 4/(2*pi*e), so distortion is 3 * 0.5*log2(4) = 3 bpp.
# Expected: terms={'bpp': 0.5, 'distortion_bpp': 3.0} loss_matches=True default_terms={}
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
import math
import torch
import torch.nn as nn
from hydra import compose, initialize
from omegaconf import open_dict
from model.model import Model, rd_loss, rd_terms

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "device=cpu", "dist.gpus=0", "train.compile=false"])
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
        return {"mse": mse, "bpp": torch.full((B,), 0.5) + self.w, "lambdas": torch.full((B,), 100.0)}

x = torch.rand(2, 3, 8, 8)
m = Model(c, Stub(), rd_loss, rank=0, terms_f=rd_terms)
m.optimize_parameters(x, x)
terms = {k: round(v, 4) for k, v in m.log.terms.items()}
loss_ok = abs(m.log.loss_v - (100.0 * 3 * 4 / (2 * math.pi * math.e) / 255**2 + 0.5)) < 1e-5
d = Model(c, Stub(), rd_loss, rank=0)
d.optimize_parameters(x, x)
print(f"terms={terms} loss_matches={loss_ok} default_terms={dict(d.log.terms)}")
EOF
