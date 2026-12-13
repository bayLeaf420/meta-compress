#!/usr/bin/env bash
# Light check (trained checkpoint, CPU, batch 1): 4 samples each at qp 0 and 63, size 256.
# Saves one 2x4 grid PNG (row 0: qp 0, row 1: qp 63) to claude_temp/sample_check/ for viewing.
# Sanity reference: the decoder output range of a real patch, same qp, via forward_one_frame.
# Expected: shape=(1, 3, 256, 256) finite=True for both qps; sample pixel range roughly within
#           [-0.5, 0.5] like the real reconstruction (property, values depend on the seed)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p claude_temp/sample_check

.venv/bin/python - <<'EOF'
import numpy as np
import torch
from PIL import Image
from third_party.DCVC.src.models.image_model import DMCI
from third_party.DCVC.src.utils.transforms import rgb2ycbcr, ycbcr2rgb
from scripts.sample_prior import sample_patch

torch.manual_seed(0)
net = DMCI().eval()
net.load_state_dict(torch.load("chkpt_b64_v3/dmci_intra_best_epoch400.pt", map_location="cpu"))
real = np.array(Image.open("eval/ales-krivec-26511.png").convert("RGB"))[600:856, 800:1056]
x = rgb2ycbcr(torch.from_numpy(real).permute(2, 0, 1)[None].float() / 255.0) - 0.5
rows = []
for qp in (0, 63):
    with torch.no_grad():
        rec = net.forward_one_frame(x, torch.tensor([qp]), recon_only=True)
    s = [sample_patch(net, qp) for _ in range(4)]
    print(f"qp={qp} shape={tuple(s[0].shape)} finite={all(bool(torch.isfinite(t).all()) for t in s)} "
          f"sample_range=[{min(t.min().item() for t in s):.2f}, {max(t.max().item() for t in s):.2f}] "
          f"real_recon_range=[{rec.min().item():.2f}, {rec.max().item():.2f}]")
    rgb = [(ycbcr2rgb(t + 0.5)[0].permute(1, 2, 0) * 255).round().byte().numpy() for t in s]
    rows.append(np.concatenate(rgb, axis=1))
Image.fromarray(np.concatenate(rows, axis=0)).save("claude_temp/sample_check/samples_qp0_qp63.png")
print("saved claude_temp/sample_check/samples_qp0_qp63.png")
EOF
