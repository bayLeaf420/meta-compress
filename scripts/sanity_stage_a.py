"""Stage A of model/training_instructions.md section 3: overfit one fixed batch with a tiny TuneableCodec on CPU.

Run: PYTHONPATH=. .venv/bin/python scripts/sanity_stage_a.py 2>&1 | tee logs/<YYYY-MM-DD_HH-MM-SS>_stage_a.log
Pass: every loss term (mean of the last 10 steps vs the first 10) falls by more than 10x, and no step is skipped.
"""
import argparse

import numpy as np
import torch
from PIL import Image
from torch.nn.utils import clip_grad_norm_

import model.tuneable.losses as losses_mod
import model.tuneable.net as net_mod
from model.tuneable.losses import tuneable_loss
from model.tuneable.net import TuneableCodec

DEC = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=128, head_dim=64, layer_types=["attn", "attn", "attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"])
TERMS = ("codelength", "dec_dist", "enc_dist")


def image_tiles(path: str, size: int) -> torch.Tensor:
    """All non-overlapping size x size tiles [N, 3, size, size] in [0, 1] of one image; the ragged edge is dropped."""
    img = torch.from_numpy(np.asarray(Image.open(path).convert("RGB"))).permute(2, 0, 1).float() / 255  # [3, H, W]
    t = img.unfold(1, size, size).unfold(2, size, size)  # [3, H, W] -> [3, H//s, W//s, s, s]
    return t.permute(1, 2, 0, 3, 4).reshape(-1, 3, size, size)  # -> [N, 3, s, s]


def main(a: argparse.Namespace) -> None:
    torch.manual_seed(a.seed)
    losses_mod.JVP_SG = not a.no_sg
    if a.fixed_rt:  # replace the (r, t) sampler with the one-step pair r = 0, t = 1
        net_mod.sample_rt = lambda B, device=None, **kw: (torch.zeros(B, device=device), torch.ones(B, device=device),
                                                          torch.zeros(B, dtype=torch.bool, device=device))
    tiles = image_tiles(a.image, a.size)
    x_ev = tiles[torch.linspace(0, len(tiles) - 1, a.n).long()]  # fixed, evenly spaced tiles for the one-step eval
    print(f"{len(tiles)} tiles of {a.size}px from {a.image}")
    net = TuneableCodec(DEC, a.dino_weights, lam=a.lam, beta=a.beta, data_proportion=0.75)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    hist, skipped = [], 0
    for step in range(a.steps):
        opt.zero_grad()
        x = tiles[torch.randint(len(tiles), (a.n,))]  # [n, 3, s, s] random tiles of the image
        net.lam = float(torch.empty(()).uniform_(a.lam_min, a.lam_max))  # one lam per step, uniform on the range
        out = net(x)
        tuneable_loss(out, None).backward()
        if not torch.isfinite(clip_grad_norm_(params, max_norm=1.0)):
            skipped += 1  # as Model: skip the step on a non-finite grad norm
            continue
        opt.step()
        hist.append({k: out[k].mean().item() for k in TERMS})
        if step % 25 == 0 or step == a.steps - 1:
            lam_tr, net.lam = net.lam, a.lam  # one-step eval at the fixed --lam
            ev = net.one_step(x_ev)
            psnr, ev_bpp = ev["psnr"].mean().item(), ev["bpp"].mean().item()
            wt = {"codelength": 1.0, "dec_dist": lam_tr, "enc_dist": lam_tr * a.beta}  # weights in tuneable_loss
            bpp = {k: v * wt[k] / x[0, 0].numel() for k, v in hist[-1].items()}  # loss contribution per pixel, in bits
            print(f"step {step:4d} lam {lam_tr:.4g} " + " ".join(f"{k} {v:.4g}bpp" for k, v in bpp.items()) + f" psnr {psnr:.2f} bpp {ev_bpp:.3f}")
    first, last = ({k: np.mean([h[k] for h in part]) for k in TERMS} for part in (hist[:10], hist[-10:]))
    for k in TERMS:
        verdict = "PASS" if first[k] > 10 * last[k] else "FAIL"
        print(f"{k}: {first[k]:.4g} -> {last[k]:.4g} ({first[k] / last[k]:.1f}x) {verdict}")
    print(f"skipped steps: {skipped} {'PASS' if skipped == 0 else 'FAIL'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="outputs/eval/ales-krivec-26511.png")
    ap.add_argument("--dino_weights", default=None, help="local DINOv3 ViT-S/16 .pth; default: random weights")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=100.0, help="lam of the one-step eval")
    ap.add_argument("--lam_min", type=float, default=0.1)
    ap.add_argument("--lam_max", type=float, default=1000.0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_sg", action="store_true", help="train through the JVP (no stop-gradient on du/dr, du/dt)")
    ap.add_argument("--fixed_rt", action="store_true", help="train only at (r, t) = (0, 1)")
    main(ap.parse_args())
