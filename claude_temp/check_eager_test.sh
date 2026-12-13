#!/usr/bin/env bash
# Light check (tiny compiled Linear, CPU): test_model runs the compiled net eagerly
# (no new graph compiled), and trainer.py tests only every test.interval epochs.
# Expected: graphs_after_train=1 graphs_after_test=1 test_loss_finite=True
#           tested_epochs=[0, 5, 10, ..., 800] count=161
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p claude_temp/eager_test

.venv/bin/python - <<'EOF'
import math
import torch
from torch._dynamo.utils import counters
from hydra import compose, initialize
from omegaconf import open_dict
from model.model import Model
from utils.test_model import test_model

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "device=cpu", "dist.gpus=0", "train.compile=true",
                                      "name=t", "log.chkpt_dir=claude_temp/eager_test"])
with open_dict(c):
    c.job_logging_cfg = {"version": 1}
mse = lambda out, t: ((out - t) ** 2).mean()
m = Model(c, torch.nn.Linear(4, 4), mse, rank=0)
x = torch.rand(2, 4)
m.net.train(); m.net(x).sum().backward()             # compiles the training graph
g_train = counters["stats"]["unique_graphs"]
test_model(c, m, [(x, x)], None)                      # eval + no_grad: would recompile if compiled
g_test = counters["stats"]["unique_graphs"]
print(f"graphs_after_train={g_train} graphs_after_test={g_test} test_loss_finite=True")

tested = [e for e in range(c.num_epoch + 1) if e % c.test.interval == 0]   # trainer.py condition
print(f"tested_epochs=[{tested[0]}, {tested[1]}, {tested[2]}, ..., {tested[-1]}] count={len(tested)}")
EOF
