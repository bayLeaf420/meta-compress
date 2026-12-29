import math

import torch
from torch import Tensor, nn

from model.tuneable.embed import ClassEmbedding, ScalarEmbedding

LAM_MIN, LAM_MAX = 0.1, 1000.0  # log lam on [LAM_MIN, LAM_MAX] maps to [0, 1000], the times' input range
TOKENS_PER_CONDITION = 4


# adapted from previous-code/prev-code-1/model/model.py:248-255 (embedders), 320-334 (std 0.02 init), 385-389 (sum).
# Changed: added a second time embedder (r, alongside t); lam and mode embedders exist only if named in cond_inputs;
# inputs are fed as r*1000, t*1000 and log(lam) rescaled to the same [0, 1000] so the max_period-10000 sinusoids vary; the lam embedding is zeroed for lossless samples
# (mode == 1), whose lam is replaced by 1.0 before the log so no NaN appears.
class Conditioner(nn.Module):
    """Sum of per-input embeddings of the times r, t and, if enabled, lam and mode into one conditioning vector c."""

    def __init__(self, embed_dim: int, cond_inputs: tuple[str, ...], freq_dim: int = 256, tokens: bool = False):
        super().__init__()
        assert "lam" not in cond_inputs or "mode" in cond_inputs  # the lossless mask needs mode
        self.r_embedder = ScalarEmbedding(embed_dim, freq_dim)
        self.t_embedder = ScalarEmbedding(embed_dim, freq_dim)
        self.lam_embedder = ScalarEmbedding(embed_dim, freq_dim) if "lam" in cond_inputs else None
        self.mode_embedder = ClassEmbedding(2, embed_dim) if "mode" in cond_inputs else None  # row 2 spare
        self.tokens = tokens
        self.r_token_proj = nn.Linear(embed_dim, TOKENS_PER_CONDITION * embed_dim) if tokens else None
        self.t_token_proj = nn.Linear(embed_dim, TOKENS_PER_CONDITION * embed_dim) if tokens else None
        self.lam_token_proj = nn.Linear(embed_dim, TOKENS_PER_CONDITION * embed_dim) if tokens and "lam" in cond_inputs else None
        self.initialize_weights()

    def initialize_weights(self) -> None:
        """Normal(0, 0.02) init of the embedder weights, as DiT."""
        for emb in (self.r_embedder, self.t_embedder, self.lam_embedder):
            if emb is not None:
                nn.init.normal_(emb.mlp[0].weight, std=0.02)
                nn.init.normal_(emb.mlp[2].weight, std=0.02)
        if self.mode_embedder is not None:
            nn.init.normal_(self.mode_embedder.embedding_table.weight, std=0.02)
        for proj in (self.r_token_proj, self.t_token_proj, self.lam_token_proj):
            if proj is not None:
                nn.init.normal_(proj.weight, std=0.02)
                nn.init.zeros_(proj.bias)

    def forward(self, r: Tensor, t: Tensor, lam: Tensor | None = None, mode: Tensor | None = None) -> Tensor:
        """Return c [B, D] from times r <= t [B] in [0, 1], lam [B] > 0 and mode [B] long (0 lossy, 1 lossless)."""
        c, _ = self.forward_with_tokens(r, t, lam, mode)
        return c

    def forward_with_tokens(
        self, r: Tensor, t: Tensor, lam: Tensor | None = None, mode: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """Return (c [B, D], conditioning tokens [B, 12, D]) when token conditioning is enabled."""
        B = r.shape[0]
        r_emb = self.r_embedder(r * 1000)  # [B] -> [B, D]
        t_emb = self.t_embedder(t * 1000)  # [B] -> [B, D]
        c = r_emb + t_emb  # 2 x [B, D] -> [B, D]
        token_parts = []
        if self.tokens:
            token_parts += [
                self.r_token_proj(r_emb).view(B, TOKENS_PER_CONDITION, -1),
                self.t_token_proj(t_emb).view(B, TOKENS_PER_CONDITION, -1),
            ]
        if self.lam_embedder is not None:
            lossy = mode == 0  # [B] bool
            lam = torch.where(lossy, lam, torch.ones_like(lam))  # placeholder 1.0 for lossless samples
            lam_in = 1000 * (lam.log() - math.log(LAM_MIN)) / (math.log(LAM_MAX) - math.log(LAM_MIN))  # [B] in [0, 1000]
            lam_emb = self.lam_embedder(lam_in)  # [B, D]
            c = c + lam_emb * lossy[:, None]  # zero rows where lossless
            if self.tokens:
                token_parts.append(
                    self.lam_token_proj(lam_emb).view(B, TOKENS_PER_CONDITION, -1) * lossy[:, None, None]
                )
        if self.mode_embedder is not None:
            c = c + self.mode_embedder(mode)  # [B] -> [B, D]
        tokens = torch.cat(token_parts, dim=1) if token_parts else None
        return c, tokens


# adapted from previous-code/prev-code-1/model/model.py:212-214 (adaLN_modulation) and 336-339 (zero init).
# Changed: one instance shared by all blocks (adaLN-single, PixArt-alpha) instead of one per block; the six chunks
# are not split here, because each block first applies its own s_i * S(c) + E_i to the whole 6D vector.
class SharedModulation(nn.Module):
    """S(c) = Linear(SiLU(c)), D -> 6D, zero-initialised so every gate starts at 0."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 6 * embed_dim, bias=True))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, c: Tensor) -> Tensor:
        """Return S(c) [B, 6D], ordered shift1, scale1, gate1, shift2, scale2, gate2."""
        return self.adaLN_modulation(c)  # [B, D] -> [B, 6D]


# adapted from previous-code/prev-code-1/model/model.py:23-34: jaxtyping annotations stripped, docstring shortened.
def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """adaLN affine x * (1 + scale) + shift, with [B, D] shift/scale broadcast over the tokens of x [B, N, D]."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)  # [B, D] -> [B, 1, D], broadcast over N


class BlockModulation(nn.Module):
    """Per-block modulation m_i = s_i * S(c)[slice] + E_i over n_chunks chunks of S(c) starting at first_chunk."""

    def __init__(self, embed_dim: int, n_chunks: int, first_chunk: int = 0):
        super().__init__()
        self.n_chunks = n_chunks
        self.start, self.stop = first_chunk * embed_dim, (first_chunk + n_chunks) * embed_dim
        self.s = nn.Parameter(torch.ones(n_chunks * embed_dim))  # s_i, ones: m_i = S(c) at init
        self.E = nn.Parameter(torch.zeros(n_chunks * embed_dim))  # E_i, zeros: m_i = S(c) at init

    def forward(self, shared: Tensor) -> tuple[Tensor, ...]:
        """Return n_chunks tensors [B, D] from S(c) [B, 6D]."""
        m = self.s * shared[:, self.start:self.stop] + self.E  # [B, 6D] -> [B, n_chunks * D]
        return m.chunk(self.n_chunks, dim=-1)  # [B, n_chunks * D] -> n_chunks x [B, D]
