#!/usr/bin/env bash
# Light check (random-init DMCI, CPU, 70x150 input -> padded to 128x192, both sides padded):
#  - output keeps the input shape
#  - a patch covering the whole padded image equals pad -> one forward -> crop
#  - patch 128 (1x2 tiles, one 64-wide edge tile) fills every pixel
# Expected: shape=(1, 3, 70, 150) whole_vs_ref_maxdiff=0.0 tiled_finite=True tiled_vs_whole_differs=True
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
import torch
import torch.nn.functional as F
from third_party.DCVC.src.models.image_model import DMCI
from scripts.reconstruct_patchwise import reconstruct_patchwise

torch.manual_seed(0)
net = DMCI().eval()
x = torch.rand(1, 3, 70, 150) - 0.5
whole = reconstruct_patchwise(net, x, qp=30, patch=256)[0]
with torch.no_grad():
    ref = net.forward_one_frame(F.pad(x, (0, 42, 0, 58), mode="replicate"), torch.tensor([30]), recon_only=True)[:, :, :70, :150]
tiled = reconstruct_patchwise(net, x, qp=30, patch=128)[0]
print(f"shape={tuple(whole.shape)} whole_vs_ref_maxdiff={(whole - ref).abs().max().item()} "
      f"tiled_finite={bool(torch.isfinite(tiled).all())} tiled_vs_whole_differs={bool((tiled != whole).any())}")
EOF
