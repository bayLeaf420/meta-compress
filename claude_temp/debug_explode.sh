#!/usr/bin/env bash
# Initial loss of a fresh Net_arch on real patches vs train_model's 1e8 explosion guard.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python - <<'PY'
import torch
from hydra import compose, initialize
from omegaconf import open_dict
from dataset.dataloader import DataloaderMode, create_dataloader
from model.model import Model, rd_loss
from model.model_arch import Net_arch
with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "random_seed=0", "device=cpu", "dist.gpus=0", "train.num_workers=2"])
with open_dict(c):
    c.job_logging_cfg = {"version": 1}
torch.manual_seed(0)
m = Model(c, Net_arch(c), rd_loss, rank=0)
x, y = next(iter(create_dataloader(c, DataloaderMode.train, 0)))
out = m.net(x)
print("real patches: mse", out["mse"].tolist(), "bpp", [round(v, 1) for v in out["bpp"].tolist()], "lambdas", [round(v, 1) for v in out["lambdas"].tolist()])
m.optimize_parameters(x, y); print("loss step 1", m.log.loss_v)
for i in range(4):
    m.optimize_parameters(x, y)
print("loss step 5", m.log.loss_v)
PY
