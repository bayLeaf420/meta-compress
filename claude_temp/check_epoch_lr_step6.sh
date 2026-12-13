#!/usr/bin/env bash
# Step 6 check: lr_for_epoch matches DCVC's get_training_strategy for epochs 0..120,
# and train_model writes that lr into the optimizer and logs it.
# Expected: lr_matches_dcvc=True epochs=121
#           optimizer_lr_by_epoch={0: 0.0002, 45: 5e-05, 70: 1e-05, 90: 0.0002, 105: 1e-06, 200: 1e-06}
#           logged_lr_calls=6
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
import logging.config  # noqa: F401  (utils.get_logger relies on it)
import sys
from types import SimpleNamespace
import torch
from hydra import compose, initialize
from omegaconf import open_dict

sys.path.insert(0, "third_party/DCVC")  # so DCVC's train_image.py finds its own src package
from train_image import get_training_strategy
from utils.train_model import lr_for_epoch, train_model

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir="])
with open_dict(c):
    c.job_logging_cfg = {"version": 1}

strategy = get_training_strategy()
ok = all(lr_for_epoch(c.train.schedule, e) == strategy[min(len(strategy) - 1, e)][1] for e in range(121))
print(f"lr_matches_dcvc={ok} epochs=121")

class Writer:
    calls = []
    def logging_with_step(self, value, step, name):
        self.calls.append((name, value))

net = torch.nn.Linear(1, 1)
model = SimpleNamespace(net=net, optimizer=torch.optim.AdamW(net.parameters(), lr=1e-4),
                        epoch=0, step=0, log=SimpleNamespace(loss_v=0.0))
w, seen = Writer(), {}
for e in (0, 45, 70, 90, 105, 200):
    model.epoch = e
    train_model(c, model, [], w)
    seen[e] = model.optimizer.param_groups[0]["lr"]
print(f"optimizer_lr_by_epoch={seen}")
print(f"logged_lr_calls={sum(n == 'lr' for n, _ in w.calls)}")
EOF
