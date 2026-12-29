"""Stage A of model/training_instructions.md section 3: overfit one fixed batch with a tiny TuneableCodec on CPU.

Settings: config/sanity_stage_a.yaml; any key can be overridden on the command line as key=value (e.g. steps=30).
Run: PYTHONPATH=. .venv/bin/python scripts/sanity_stage_a.py 2>&1 | tee logs/<YYYY-MM-DD_HH-MM-SS>_stage_a.log
Pass: every loss term (mean of the last 10 steps vs the first 10) falls by more than 10x, and no step is skipped.
"""
import os
import time

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from torch.nn.utils import clip_grad_norm_
from torchvision.utils import save_image

from model.tuneable.losses import encoder_velocity, tuneable_loss, velocity_kl
from model.tuneable.net import TuneableCodec
from utils.train_model import lam_range_for_epoch

TERMS = ("codelength", "dec_dist", "enc_dist")


def image_tiles(path: str, size: int) -> torch.Tensor:
    """All non-overlapping size x size tiles [N, 3, size, size] in [0, 1] of one image; the ragged edge is dropped."""
    img = torch.from_numpy(np.asarray(Image.open(path).convert("RGB"))).permute(2, 0, 1).float() / 255  # [3, H, W]
    t = img.unfold(1, size, size).unfold(2, size, size)  # [3, H, W] -> [3, H//s, W//s, s, s]
    return t.permute(1, 2, 0, 3, 4).reshape(-1, 3, size, size)  # -> [N, 3, s, s]


def prior_summary(net: TuneableCodec) -> str:
    if net.mass:
        return (f"prior K={net.prior.K} mean {net.prior.mean.mean().item():.3f} "
                f"scale {torch.nn.functional.softplus(net.prior.scale).mean().item():.3f}")
    return f"prior N({net.mu_p.item():.3f}, {net.sigma_p.item():.3f}^2)"


def main(a: DictConfig) -> None:
    torch.manual_seed(a.seed)
    tiles = image_tiles(a.image, a.size)
    x_ev = tiles[torch.linspace(0, len(tiles) - 1, a.n).long()]  # fixed, evenly spaced tiles for the one-step eval
    print(f"{len(tiles)} tiles of {a.size}px from {a.image}")
    kw = OmegaConf.to_container(a.tuneable)
    net = TuneableCodec(**kw)  # lam_range is set every step from lam_curriculum below
    params = [p for p in net.parameters() if p.requires_grad]
    prior = list(net.prior_parameters())  # the learnable prior trains at prior_lr_scale * lr
    rest = [p for p in params if all(p is not q for q in prior)]
    opt = torch.optim.Adam([{"params": rest}, {"params": prior, "lr": a.lr * a.prior_lr_scale}], lr=a.lr)
    # linear warmup from lr * 1e-3 to lr over warmup_steps, then cosine down to min_lr at the last step
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=1e-3, total_iters=a.warmup_steps),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps - a.warmup_steps, eta_min=a.min_lr),
    ], milestones=[a.warmup_steps])
    hist, skipped = [], 0
    for step in range(a.steps):
        opt.zero_grad()
        x = tiles[torch.randint(len(tiles), (a.n,))]  # [n, 3, s, s] random tiles of the image
        net.lam_range = lam_range_for_epoch(a.lam_curriculum, step)  # step as the ramp unit; lam log-uniform per image
        out = net(x)
        tuneable_loss(out, None).backward()
        if not torch.isfinite(clip_grad_norm_(params, max_norm=a.clip_norm)):
            skipped += 1  # as Model: skip the step on a non-finite grad norm
            sched.step()  # the schedule follows the step count, skipped or not
            continue
        opt.step()
        sched.step()
        hist.append({k: out[k].mean().item() for k in TERMS})
        if step % 25 == 0 or step == a.steps - 1:
            ev = net.one_step(x_ev)  # at net.lam, the fixed eval lam
            psnr, ev_bpp = ev["psnr"].mean().item(), ev["bpp"].mean().item()
            w = 1 / (1 + out["lam"])  # [B] per-image weight, as tuneable_loss
            wt = {"codelength": w, "dec_dist": w * out["lam"], "enc_dist": w * out["lam"] * out["beta"]}
            bpp = {k: (wt[k] * out[k]).mean().item() / x[0, 0].numel() for k in TERMS}  # [B] -> loss bits per pixel
            lo, hi = out["lam"].min().item(), out["lam"].max().item()
            print(f"step {step:4d} lr {opt.param_groups[0]['lr']:.2e} {prior_summary(net)} lam [{lo:.3g}, {hi:.3g}] " + " ".join(f"{k} {v:.4g}bpp" for k, v in bpp.items())
                  + f" psnr {psnr:.2f} bpp {ev_bpp:.3f}")
    first, last = ({k: np.mean([h[k] for h in part]) for k in TERMS} for part in (hist[:10], hist[-10:]))
    for k in TERMS:
        verdict = "PASS" if first[k] > 10 * last[k] else "FAIL"
        print(f"{k}: {first[k]:.4g} -> {last[k]:.4g} ({first[k] / last[k]:.1f}x) {verdict}")
    print(f"skipped steps: {skipped} {'PASS' if skipped == 0 else 'FAIL'}")
    out_dir = os.path.join(a.recon_dir, time.strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(out_dir, exist_ok=True)
    rows = [x_ev]  # row 0: the fixed eval tiles; then per lam a row decoded from mu and a row decoded from eps_hat
    if net.mass:
        noise = eps = None
    else:
        noise = torch.randn(x_ev.shape, generator=torch.Generator().manual_seed(0))  # same noise for every lam
        eps = net.mu_p.detach() + net.sigma_p.detach() * torch.randn(x_ev.shape, generator=torch.Generator().manual_seed(1))  # prior target
    B = len(x_ev)
    zero, one, mode = torch.zeros(B), torch.ones(B), torch.zeros(B, dtype=torch.long)
    for lam in a.recon_lams:
        ev = net.one_step(x_ev, lam=lam)  # decoded from mu
        # adapted from TuneableCodec.one_step: the decoder gets the sample eps_hat = mu + sigma * noise, as in training
        with torch.no_grad():
            lam_b = torch.full((B,), float(lam))
            if net.mass:
                y = net.enc.pred(x_ev, zero, one, lam_b, mode)  # unquantized endpoint
                x_s, _ = net.dec.pred(y, zero, one, lam_b, mode)  # [n, 3, s, s]
                vkl = None
            else:
                mu, sigma = net.enc.pred(x_ev, zero, one, lam_b, mode)  # 2 x [n, 3, s, s]
                x_s, _ = net.dec.pred(mu + sigma * noise, zero, one, lam_b, mode)  # [n, 3, s, s]
                a_v, B_v, _, _ = encoder_velocity(net.enc, x_ev, eps - x_ev, zero, one, lam_b, mode)  # first step, as in training
                vkl = velocity_kl(a_v, B_v, x_ev, net.mu_p, net.sigma_p).mean().item() / x_ev[0, 0].numel()  # bits per pixel
        psnr_s = (10 * torch.log10(1 / (x_s.clamp(0, 1) - x_ev).pow(2).flatten(1).mean(1))).mean().item()
        rows += [ev["x_phi"].clamp(0, 1), x_s.clamp(0, 1)]
        if net.mass:
            print(f"recon lam {lam:g}: psnr from quantized endpoint {ev['psnr'].mean().item():.2f}"
                  f"  psnr from unquantized endpoint {psnr_s:.2f}  bpp (mass) {ev['bpp'].mean().item():.3f}")
        else:
            print(f"recon lam {lam:g}: mean sigma {sigma.mean().item():.4f}  psnr from mu {ev['psnr'].mean().item():.2f}"
                  f"  psnr from eps_hat {psnr_s:.2f}  bpp (eps-KL) {ev['bpp'].mean().item():.3f}  bpp (velocity KL) {vkl:.3f}")
    save_image(torch.cat(rows), os.path.join(out_dir, "recon_grid.png"), nrow=B)  # [(1+2L)*n, 3, s, s] grid
    if net.mass:
        print(f"saved {out_dir}/recon_grid.png: row 0 originals; then for lam = {list(a.recon_lams)} a row from the "
              "quantized endpoint, a row from the unquantized endpoint")
    else:
        print(f"saved {out_dir}/recon_grid.png: row 0 originals; then for lam = {list(a.recon_lams)} a row from mu, "
              f"a row from eps_hat")

if __name__ == "__main__":
    main(OmegaConf.merge(OmegaConf.load("config/sanity_stage_a.yaml"), OmegaConf.from_cli()))  # plain load, no Hydra
