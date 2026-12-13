#!/usr/bin/env bash
# Skipped-step counter: Model counts non-finite-gradient batches, train_model logs the count.
# Also: utils.utils imports logging.config itself (fresh interpreter, nothing else imported).
# Expected: logging_config_loaded=True
#           skipped_after_good=0 skipped_after_nan=1 loaded_after_nan_params_unchanged=True
#           logged=[('skipped_steps', 1)]
set -euo pipefail
cd "$(dirname "$0")/.."

# Fresh interpreter that imports only utils.utils: does logging.config exist?
.venv/bin/python -c "import utils.utils, logging; print('logging_config_loaded=' + str(hasattr(logging, 'config')))"

.venv/bin/python - <<'EOF'
from types import SimpleNamespace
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
m = Model(c, Net_arch(c), rd_loss, rank=0)

x = torch.rand(2, 3, 256, 256)
for _ in range(5):  # warm up: a fresh model's loss is above train_model's 1e8 guard
    m.optimize_parameters(x, x)
good = m.log.skipped_steps
before = [p.detach().clone() for p in m.net.parameters()]
bad = x.clone(); bad[0, 0, 0, 0] = float("nan")
m.optimize_parameters(bad, bad)
unchanged = all(torch.equal(a, b) for a, b in zip(before, m.net.parameters()))
print(f"skipped_after_good={good} skipped_after_nan={m.log.skipped_steps} loaded_after_nan_params_unchanged={unchanged}")

# train_model logs the counter at each summary step (loss is NaN-free here: use the good batch).
class Writer:
    calls = []
    def logging_with_step(self, value, step, name):
        self.calls.append((name, value))
w = Writer()
train_model(c, m, [(x, x)], w)
print("logged=" + str([(n, v) for n, v in w.calls if n == "skipped_steps"]))
EOF
