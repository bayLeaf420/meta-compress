"""Reproduce the bf16-autocast backward dtype error and name the op, with anomaly detection; device from argv."""
import sys
import traceback
import torch
from model.tuneable.net import TuneableCodec

dec_net = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=32, head_dim=32, layer_types=["attn"], dw_kernel=3,
               ffn_ratio=1.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"], freq_dim=32)
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
torch.manual_seed(0)
net = TuneableCodec(dec_net=dec_net, lam=10.0, beta=0.0, n_min=1, n_max=1, alpha=0.1, gamma=0.1).to(dev)
x = torch.rand(2, 3, 32, 32, device=dev)

for part in ("enc", "dec", "both"):
    net.zero_grad()
    torch.manual_seed(1)
    with torch.autograd.detect_anomaly(check_nan=False):
        with torch.autocast(dev, dtype=torch.bfloat16):
            out = net(x)
        loss = {"enc": out["codelength"], "dec": out["dec_dist"], "both": out["codelength"] + out["dec_dist"]}[part]
        try:
            loss.float().mean().backward()
            print(f"{part}: backward OK")
        except RuntimeError as e:
            print(f"{part}: backward FAILED: {str(e).splitlines()[0]}")
            traceback.print_exc()
