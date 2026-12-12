# adapted from previous-code/prev-code-2/layers/embedder.py:1-74 (dct_conv_weight, Patchify, Unpatchify).
# Changed: dct_conv_weight orders its output channels frequency-first, sorted by (u + v, u, channel), i.e. zigzag over
# frequency with the colour channels interleaved at each frequency (the original was channel-major). Why: Patchify's
# dirac_ init keeps only the first embed_dim channels, so when embed_dim < p**2 * C channel-major order dropped whole
# colour channels (patch 16, embed_dim 512: all of B); frequency-first keeps the lowest frequencies of every channel.
# Unpatchify uses the same weight in its transposed conv, so it stays the exact inverse.
# ScalarEmbedding and ClassEmbedding: adapted from previous-code/prev-code-2/layers/embedder.py:78-127. Changed only
# the annotation t: float -> t: Tensor (the code indexes t[:, None]) and added shape comments.
# type: ignore
import math

import numpy as np
import torch
from scipy.fft import dct
from torch import Tensor, nn
from torch.nn import init


def dct_conv_weight(patch_size: int, in_chans: int) -> Tensor:
    """Per-channel orthonormal 2D DCT-II as a (p**2 * C, C, p, p) conv weight, frequency-first outputs."""

    d = dct(np.eye(patch_size), norm="ortho", axis=0)  # row k is the k-th 1D basis vector
    basis = np.einsum("ab,cd->acbd", d, d).reshape(patch_size**2, patch_size, patch_size)  # type: ignore
    weight = np.einsum("ij,kxy->ikjxy", np.eye(in_chans), basis)
    weight = weight.reshape(in_chans * patch_size**2, in_chans, patch_size, patch_size)  # channel-major: n = c*p² + u*p + v

    p2 = patch_size**2
    order = sorted(
        range(in_chans * p2), key=lambda n: ((n % p2) // patch_size + n % patch_size, (n % p2) // patch_size, n // p2)
    )
    return torch.from_numpy(weight[order])  # [p²C, C, p, p] rows reordered by (u + v, u, channel)


class Patchify(nn.Module):
    def __init__(self, patch_size=16, in_chans=3, embed_dim=768, norm_layer=None):
        super().__init__()
        self.patch_size, self.in_chans, self.embed_dim = patch_size, in_chans, embed_dim
        n = patch_size**2 * in_chans
        self.dct = nn.Conv2d(in_chans, n, kernel_size=patch_size, stride=patch_size)
        self.dct.requires_grad_(False)  # fixed DCT basis: weight and bias stay at their init
        self.proj = nn.Conv2d(n, embed_dim, kernel_size=1)
        self.scale = nn.Parameter(torch.empty(1, n, 1, 1))
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self, noise_std: float = 1e-2):
        w = dct_conv_weight(self.patch_size, self.in_chans)
        self.dct.weight.copy_(w.to(self.dct.weight.dtype))
        init.zeros_(self.dct.bias)
        init.zeros_(self.scale)
        # identity init the proj layer
        init.dirac_(self.proj.weight).add_((noise_std / math.sqrt(self.proj.in_channels)) * torch.randn_like(self.proj.weight))
        init.zeros_(self.proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.dct(x)  # (B, p²C, H/p, W/p)
        x = x * 2.0 * torch.sigmoid(self.scale * x)  # identity at init
        x = self.proj(x)  # (B, D, H/p, W/p)
        return self.norm(x.permute(0, 2, 3, 1))  # (B, H/p, W/p, D)


class Unpatchify(nn.Module):
    def __init__(self, patch_size=16, out_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size, self.out_chans, self.embed_dim = patch_size, out_chans, embed_dim
        n = patch_size**2 * out_chans
        self.proj = nn.Conv2d(embed_dim, n, kernel_size=1)
        self.idct = nn.ConvTranspose2d(n, out_chans, kernel_size=patch_size, stride=patch_size)
        self.idct.requires_grad_(False)  # fixed IDCT basis: weight and bias stay at their init
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self, noise_std: float = 1e-2):
        # DCT is orthonormal, so the transposed conv with the same weight is the IDCT
        w = dct_conv_weight(self.patch_size, self.out_chans)
        self.idct.weight.copy_(w.to(self.idct.weight.dtype))
        init.zeros_(self.idct.bias)
        # identity init the proj layer
        init.dirac_(self.proj.weight).add_((noise_std / math.sqrt(self.proj.in_channels)) * torch.randn_like(self.proj.weight))
        init.zeros_(self.proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj(x.permute(0, 3, 1, 2))  # (B, p²C, H/p, W/p)
        return self.idct(x)  # (B, C, H, W)


class ScalarEmbedding(nn.Module):
    """Class used for embedding both time-step and rate-distortion lambda."""

    def __init__(self, embed_dim: int, freq_dim: int = 256):
        super().__init__()
        self.d_freq = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, embed_dim, bias=True), nn.SiLU(), nn.Linear(embed_dim, embed_dim, bias=True)
        )

    @staticmethod
    def timestep_embedding(t: Tensor, dim: int, max_period: float = 10000) -> Tensor:
        """Lift a scalar per batch element to `dim` sinusoidal features (cos then sin)."""
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(
            device=t.device
        )
        args = t[:, None].float() * freqs[None]  # [B] -> [B, dim//2]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [B, dim//2] -> [B, 2*(dim//2)]
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: Tensor) -> Tensor:
        """Embed one scalar per batch element into the conditioning width."""
        t_freq = self.timestep_embedding(t, self.d_freq)  # [B] -> [B, freq_dim]
        t_emb = self.mlp(t_freq)  # [B, freq_dim] -> [B, embed_dim]
        return t_emb


class ClassEmbedding(nn.Module):
    """Class to condition on lossy v/s lossless instead of class label."""

    def __init__(self, num_class: int, embed_dim: int):
        super().__init__()
        # +1 row reserves an unconditional / dropped-label slot.
        self.embedding_table = nn.Embedding(num_class + 1, embed_dim)

    def forward(self, label) -> Tensor:
        """Look up one conditioning vector per batch element."""
        embeddings = self.embedding_table(label)  # [B] long -> [B, embed_dim]
        return embeddings
