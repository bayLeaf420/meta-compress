import torch.nn.functional as F
from torch import Tensor, nn

from model.tuneable.layers.ffn_layers import Mlp


# No library or reference covers this exact mapping, because it is specific to this codec (training_instructions.md
# section 2 item 1); it is assembled from nn.Linear, F.pixel_shuffle and the repo's Mlp.
class Adapter(nn.Module):
    """Map DINOv3 patch tokens to an image-sized eps: per-token linear, pixel-shuffle unpatchify, per-pixel MLP."""

    def __init__(self, dino_dim: int, out_chans: int = 3, hidden: int = 64, dino_patch: int = 16):
        super().__init__()
        self.dino_patch = dino_patch
        self.proj = nn.Linear(dino_dim, out_chans * dino_patch**2)
        self.mlp = Mlp(out_chans, hidden, out_chans)  # one hidden layer, applied to each pixel

    def forward(self, tokens: Tensor) -> Tensor:
        """tokens [B, h, w, D_dino] on DINOv3's patch grid -> eps [B, C, h * 16, w * 16]."""
        x = self.proj(tokens)  # [B, h, w, D_dino] -> [B, h, w, C * p^2]
        x = F.pixel_shuffle(x.permute(0, 3, 1, 2), self.dino_patch)  # [B, C * p^2, h, w] -> [B, C, h * p, w * p]
        x = self.mlp(x.permute(0, 2, 3, 1))  # [B, H, W, C] -> [B, H, W, C] per-pixel MLP
        return x.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
