import sys
from pathlib import Path

import torch
from torch import Tensor, nn

DINOV3_DIR = Path(__file__).resolve().parents[2] / "third_party" / "dinov3"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# No reference covers this wrapper, because it only freezes DINOv3 and reshapes its output for the Adapter; the model
# is built unchanged by the vendored third_party/dinov3 builder dinov3_vits16. torch.hub.load(source="local") is not
# used because DINOv3's hubconf.py also imports its segmentation heads, which need torchmetrics (not installed).
class Teacher(nn.Module):
    """Frozen DINOv3 ViT-S/16 returning final-layer normed patch tokens [B, H/16, W/16, 384]."""

    def __init__(self, weights: str | None):
        super().__init__()
        # weights: local .pth path, a Hugging Face repo id (e.g. facebook/dinov3-vits16-pretrain-lvd1689m, loaded with
        # transformers), or None for random weights, for smoke tests only
        self.hf = weights is not None and not Path(weights).is_file()
        if self.hf:
            from transformers import AutoModel  # installed on the server only

            self.net = AutoModel.from_pretrained(weights)
            self.n_prefix = 1 + self.net.config.num_register_tokens  # CLS + register tokens ahead of the patches
        elif str(DINOV3_DIR) not in sys.path:
            sys.path.insert(0, str(DINOV3_DIR))  # DINOv3's modules import each other as `dinov3.*`
        if not self.hf:
            from dinov3.hub.backbones import dinov3_vits16

            kwargs = {"pretrained": True, "weights": weights} if weights is not None else {"pretrained": False}
            self.net = dinov3_vits16(**kwargs)
        self.net.requires_grad_(False).eval()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True) -> "Teacher":
        """Stay in eval mode whatever the parent module does."""
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        """x [B, 3, H, W] in [0, 1], H and W divisible by 16 -> tokens [B, H/16, W/16, D]."""
        assert x.shape[-2] % 16 == 0 and x.shape[-1] % 16 == 0
        x = (x - self.mean) / self.std  # ImageNet normalisation, as DINOv3's LVD weights expect
        if self.hf:  # transformers' last_hidden_state is already passed through the final LayerNorm
            h, w = x.shape[-2] // 16, x.shape[-1] // 16
            tokens = self.net(pixel_values=x).last_hidden_state[:, self.n_prefix:]  # [B, P + h*w, D] -> [B, h*w, D]
            return tokens.unflatten(1, (h, w))  # [B, h*w, D] -> [B, h, w, D]
        (tokens,) = self.net.get_intermediate_layers(x, n=1, reshape=True)  # [B, 3, H, W] -> [B, D, H/16, W/16]
        return tokens.permute(0, 2, 3, 1)  # [B, D, h, w] -> [B, h, w, D]
