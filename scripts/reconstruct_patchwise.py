"""Patch-wise DMCI reconstruction of one image, for looking at reconstruction quality.

Run from the repo root: python -m scripts.reconstruct_patchwise --qps 0 21 42 63
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from third_party.DCVC.src.models.image_model import DMCI
from third_party.DCVC.src.utils.metrics import calc_psnr
from third_party.DCVC.src.utils.transforms import rgb2ycbcr, ycbcr2rgb


@torch.no_grad()
def reconstruct_patchwise(net: DMCI, x: torch.Tensor, qp: int, patch: int = 256) -> tuple[torch.Tensor, float]:
    """Reconstruct x [1, 3, H, W] (DMCI input range) one patch at a time, with DMCI's estimated bits; patch a multiple of 64."""
    _, _, H, W = x.shape
    # 64, not test_video.py's 16: the CUDA proxy pads y to a multiple of 4 internally, forward_one_frame does not
    pad_r, pad_b = DMCI.get_padding_size(H, W, 64)
    x_pad = F.pad(x, (0, pad_r, 0, pad_b), mode="replicate")  # [1, 3, H, W] -> [1, 3, H+pad_b, W+pad_r]
    qp_t = torch.tensor([qp], device=x.device)  # forward_one_frame indexes its scale tables with a [B] tensor
    out = torch.empty_like(x_pad)
    bits = 0.0  # summed over all tiles, padding included
    for i in range(0, x_pad.shape[2], patch):
        for j in range(0, x_pad.shape[3], patch):
            tile = x_pad[:, :, i:i + patch, j:j + patch]  # [1, 3, <=patch, <=patch]; edge tiles stay multiples of 64
            r = net.forward_one_frame(tile, qp_t)  # dict: x_hat [1, 3, h, w], bits_y [1], bits_z [1], ...
            out[:, :, i:i + patch, j:j + patch] = r["x_hat"]
            bits += (r["bits_y"] + r["bits_z"]).item()  # estimate: DMCI adds U(-½, ½) noise in place of rounding
    return out[:, :, :H, :W], bits  # [1, 3, H+pad_b, W+pad_r] -> [1, 3, H, W] crop the padding off


def main():
    """Reconstruct one image at each qp, print its estimated bpp and PSNR, and save the reconstruction as PNG."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="chkpt_b64_v3/dmci_intra_best_epoch400.pt")
    parser.add_argument("--image", default="eval/ales-krivec-26511.png")
    parser.add_argument("--qps", type=int, nargs="+", default=[0, 21, 42, 63])  # 0 lowest quality, 63 highest
    parser.add_argument("--patch", type=int, default=256)
    parser.add_argument("--out_dir", default="eval_recon")
    args = parser.parse_args()

    torch.manual_seed(0)  # the bits estimate is noisy; fixed seed makes reruns print the same bpp
    net = DMCI().eval()
    net.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    rgb = np.array(Image.open(args.image).convert("RGB"))  # [H, W, 3] uint8
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0  # [H, W, 3] -> [1, 3, H, W] in [0, 1]
    x = rgb2ycbcr(x) - 0.5  # input prep as DCVC/test_video.py:95,119
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.image))[0]
    for qp in args.qps:
        x_hat, bits = reconstruct_patchwise(net, x, qp, args.patch)
        bpp = bits / (rgb.shape[0] * rgb.shape[1])  # over the original pixels, not the padded ones
        rgb_hat = torch.clamp(ycbcr2rgb(x_hat + 0.5) * 255, 0, 255)[0].permute(1, 2, 0)  # [1, 3, H, W] -> [H, W, 3]
        psnr = calc_psnr(rgb, rgb_hat.numpy())  # on unrounded values, as DCVC/test_video.py:57-59
        print(f"qp={qp} bpp={bpp:.4f} psnr={psnr:.2f} dB")
        Image.fromarray(rgb_hat.round().byte().numpy()).save(os.path.join(args.out_dir, f"{stem}_qp{qp}.png"))


if __name__ == "__main__":
    main()
