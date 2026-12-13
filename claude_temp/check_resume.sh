#!/usr/bin/env bash
# Does the template's resume path work for our runs?
# 1. Can torch.load (default weights_only=True since torch 2.6) read the saved .state?
# 2. Does Model.load_network's key handling load weights into a DDP-wrapped net?
#    (1-process DDP on CPU with gloo, same calls as model.py load_network)
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
import os
from collections import OrderedDict
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# 1. the .state saved by the step-7 smoke run (same code path as the server run)
p = "claude_temp/trainer_step7/chkpt/dmci_intra_4.state"
try:
    torch.load(p, map_location="cpu")
    print("state_loads_with_default_weights_only=True")
except Exception as e:
    print("state_loads_with_default_weights_only=False:", type(e).__name__, str(e).splitlines()[0][:120])
s = torch.load(p, map_location="cpu", weights_only=False)
print("betas_type=" + type(s["optimizer"]["param_groups"][0]["betas"]).__name__)

# 2. load_network: strips "module." then calls self.net.load_state_dict(..., strict=False) on the DDP net
os.environ.update(MASTER_ADDR="localhost", MASTER_PORT="29511")
dist.init_process_group("gloo", rank=0, world_size=1)
torch.manual_seed(0); src = torch.nn.Linear(4, 4)
torch.manual_seed(1); ddp = DDP(torch.nn.Linear(4, 4))
saved = src.state_dict()                                   # save_network saves net.module's keys: no prefix
clean = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in saved.items())
res = ddp.load_state_dict(clean, strict=False)             # what load_network does
print(f"ddp_weights_loaded={torch.equal(ddp.module.weight, src.weight)} "
      f"missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
dist.destroy_process_group()
EOF
