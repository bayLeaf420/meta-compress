import torch


def readout(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, limit: torch.Tensor, chunk: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked softmax readout, one key chunk at a time, merging partial results in log space."""
    B, N = q.shape[0], k.shape[0]
    m = torch.full((B,), -torch.inf, dtype=q.dtype)  # running max score per query
    z = torch.zeros(B, dtype=q.dtype)  # running sum of exp(s - m)
    acc = torch.zeros(B, v.shape[1], dtype=q.dtype)  # running sum of exp(s - m) * v
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        s = scale * (q @ k[start:end].T)  # [B, D] @ [D, C] -> [B, C]
        idx = torch.arange(start, end)
        s = s.masked_fill(idx[None, :] >= limit[:, None], -torch.inf)
        m_new = torch.maximum(m, s.amax(1))  # [B, C] -> [B]
        shift = m_new
        alpha = torch.exp(m - shift)  # rescales the old partials to the new max; 0 if m = -inf
        p = torch.exp(s - shift[:, None])  # [B, C]
        z = z * alpha + p.sum(1)
        acc = acc * alpha[:, None] + p @ v[start:end]  # [B, C] @ [C, Dv] -> [B, Dv]
        m = m_new
    out = acc / torch.where(z > 0, z, torch.ones_like(z))[:, None]
    lse = m + torch.log(z)  # -inf where nothing was seen
    return out, lse
