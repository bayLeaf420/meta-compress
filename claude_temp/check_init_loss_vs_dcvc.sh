#!/usr/bin/env bash
# Is MSE ~1e6 at init a property of DMCI itself or of our wiring?
# Runs DCVC's own path (ImageFolder -> DMCI.forward, as train_image.py:74) and
# our Net_arch on the same 4 images with identical weights, for 3 init seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=claude_temp/dcvc_init_root
mkdir -p "$ROOT"
.venv/bin/python - "$ROOT" <<'EOF'
import json, os, sys
import numpy as np
import torch
from hydra import compose, initialize

root = sys.argv[1]
imgs = [os.path.abspath(f"inputs/DIV2K_train_HR/{i:04d}.png") for i in range(1, 5)]
json.dump(imgs, open(f"{root}/description.json", "w"))  # absolute paths: os.path.join keeps them

sys.path.insert(0, "third_party/DCVC")  # DCVC's own import root, as train_image.py uses
from src.datasets.image_dataset import ImageFolder
from src.models.image_model import DMCI
from src.utils.common import get_training_lambdas
from src.utils.transforms import rgb2ycbcr, rgb2ycbcr_np
from model.model_arch import Net_arch

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=."])

# 1. Colour conversion: our torch rgb2ycbcr vs DCVC's numpy one on a random image.
rgb = np.random.default_rng(0).random((64, 64, 3)).astype(np.float32)
ours = rgb2ycbcr(torch.from_numpy(rgb).permute(2, 0, 1)).permute(1, 2, 0).numpy()
print(f"colour_conversion_max_abs_diff={np.abs(ours - rgb2ycbcr_np(rgb)).max():.2e}")

lambdas = get_training_lambdas(c.train.lambdas, DMCI.qp_num())
for seed in (0, 1, 2):
    torch.manual_seed(seed); import random; random.seed(seed)
    ds = ImageFolder(root, 256, 256, DMCI.qp_num(), lambdas)
    x, qp, lam = (torch.stack(t) for t in zip(*[ds[i] for i in range(4)]))
    dcvc = DMCI().eval()
    torch.manual_seed(100)
    with torch.no_grad():
        loss, info = dcvc(x, qp, lambdas=lam, get_loss_info=True)  # DCVC's training call
        r = dcvc.forward_one_frame(x, qp)
    ours_net = Net_arch(c).eval()
    ours_net.load_state_dict(dcvc.state_dict())
    with torch.no_grad():
        o = ours_net.forward_one_frame(x, qp)  # Net_arch after its colour step = same input
    print(f"seed={seed} dcvc_mse=[{info['mse'].strip()}] dcvc_loss={loss.item():.3e} "
          f"x_hat_absmax={r['x_hat'].abs().max().item():.1f} input_absmax={x.abs().max().item():.2f} "
          f"ours_mse_equal={torch.allclose(o['mse'], r['mse'], rtol=1e-4)}")
EOF
