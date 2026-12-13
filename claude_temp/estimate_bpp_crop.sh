#!/usr/bin/env bash
# One-off: estimated bpp of the 300x200 eval crop (from check_reconstruct_cli.sh), patch 256,
# qp 0/21/42/63, two noise seeds. bits = bits_y + bits_z summed over tiles (padding included),
# divided by the ORIGINAL pixel count 300*200. DMCI's estimate adds U(-0.5, 0.5) noise, so it varies by seed.
# Expected: 4 lines "qp=<n> bpp_seed0=<x> bpp_seed1=<y> psnr=<z>", bpp rising with qp; psnr matches the CLI run.
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from third_party.DCVC.src.models.image_model import DMCI
from third_party.DCVC.src.utils.metrics import calc_psnr
from third_party.DCVC.src.utils.transforms import rgb2ycbcr, ycbcr2rgb

net = DMCI().eval()
net.load_state_dict(torch.load("chkpt_b64_v3/dmci_intra_best_epoch400.pt", map_location="cpu"))
rgb = np.array(Image.open("claude_temp/recon_check/crop.png").convert("RGB"))
x = rgb2ycbcr(torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0) - 0.5
H, W = x.shape[2:]
pad_r, pad_b = DMCI.get_padding_size(H, W, 64)
x_pad = F.pad(x, (0, pad_r, 0, pad_b), mode="replicate")
for qp in (0, 21, 42, 63):
    bpps = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        bits, out = 0.0, torch.empty_like(x_pad)
        with torch.no_grad():
            for i in range(0, x_pad.shape[2], 256):
                for j in range(0, x_pad.shape[3], 256):
                    r = net.forward_one_frame(x_pad[:, :, i:i + 256, j:j + 256], torch.tensor([qp]))
                    bits += (r["bits_y"] + r["bits_z"]).item()
                    out[:, :, i:i + 256, j:j + 256] = r["x_hat"]
        bpps.append(bits / (H * W))
    rgb_hat = torch.clamp(ycbcr2rgb(out[:, :, :H, :W] + 0.5) * 255, 0, 255)[0].permute(1, 2, 0).numpy()
    print(f"qp={qp} bpp_seed0={bpps[0]:.4f} bpp_seed1={bpps[1]:.4f} psnr={calc_psnr(rgb, rgb_hat):.2f}")
EOF
