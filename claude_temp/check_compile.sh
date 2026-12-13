#!/usr/bin/env bash
# Change 3 check (CPU, a few minutes of compiling): with train.compile=true, Model's
# compiled net gives the same loss as an uncompiled copy, trains, and keeps plain
# state_dict keys. Also counts graph breaks (0 = one graph per forward).
# Expected: same_loss=True params_changed=True keys_unprefixed=True graph_breaks=<n>
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
import torch, torch._dynamo
from hydra import compose, initialize
from omegaconf import open_dict
from model.model import Model, rd_loss
from model.model_arch import Net_arch

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "device=cpu", "dist.gpus=0"])
with open_dict(c):
    c.job_logging_cfg = {"version": 1}
torch.manual_seed(0)
m = Model(c, Net_arch(c), rd_loss, rank=0)
ref = Net_arch(c); ref.load_state_dict(m.net.state_dict())
x = torch.rand(2, 3, 128, 128)

m.net.eval(); ref.eval()  # eval: qp fixed, so both see the same qps; bpp noise seeded below
with torch.no_grad():
    torch.manual_seed(1); a = rd_loss(m.net(x), x)
    torch.manual_seed(1); b = rd_loss(ref(x), x)
before = [p.detach().clone() for p in m.net.parameters()]
m.optimize_parameters(x, x)
changed = any(not torch.equal(p0, p) for p0, p in zip(before, m.net.parameters()))
expl = torch._dynamo.explain(ref)(x)
print(f"same_loss={torch.allclose(a, b, rtol=1e-3)} params_changed={changed} "
      f"keys_unprefixed={not any('_orig_mod' in k for k in m.net.state_dict())} "
      f"graph_breaks={expl.graph_break_count}")
EOF
