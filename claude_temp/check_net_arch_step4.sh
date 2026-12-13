#!/usr/bin/env bash
# Step 4 check (CPU): Net_arch maps RGB [B,3,256,256] to {mse, bpp, lambdas, ...}.
# Expected: keys=['bits_y', 'bits_z', 'bpp', 'lambdas', 'mse', 'x_hat']
#           train shapes mse=(2,) bpp=(2,) lambdas=(2,) finite=True
#           eval_lambdas_mse_repeatable=True eval_bpp_noisy=True lambdas_in_state_dict=False grads_reach_qscale=True
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
import torch
from hydra import compose, initialize
from model.model_arch import Net_arch

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=."])
net = Net_arch(c)
x = torch.rand(2, 3, 256, 256)

net.train()
out = net(x)
loss = (out["lambdas"] * out["mse"] + out["bpp"]).mean()
loss.backward()
print("keys=" + str(sorted(out)))
print(f"train shapes mse={tuple(out['mse'].shape)} bpp={tuple(out['bpp'].shape)} "
      f"lambdas={tuple(out['lambdas'].shape)} finite={bool(torch.isfinite(loss))}")

net.eval()
with torch.no_grad():
    a, b = net(x), net(x)
print(f"eval_lambdas_mse_repeatable={torch.equal(a['mse'], b['mse']) and torch.equal(a['lambdas'], b['lambdas'])} "
      f"eval_bpp_noisy={not torch.equal(a['bpp'], b['bpp'])} "
      f"lambdas_in_state_dict={'lambdas' in net.state_dict()} "
      f"grads_reach_qscale={net.q_scale_y_enc.grad is not None}")
EOF
