"""Check that the attention tangent equals a sum of plain attention calls, in value and in its gradient (notes, JVP of attention)."""
import torch

torch.manual_seed(0)
B, H, N, d = 2, 3, 7, 4
s = d ** -0.5
dt = torch.float64


def attn(q, k, v):
    """Plain softmax attention, [B, H, N, d] x3 -> [B, H, N, dv]."""
    P = torch.softmax(s * q @ k.transpose(-1, -2), dim=-1)  # [B, H, N, N]
    return P @ v


def tangent_decomposed(q, k, v, tq, tk, tv):
    """Tangent of attn written with plain attention calls only (same weights, stacked values)."""
    vk = (v.unsqueeze(-1) * k.unsqueeze(-2)).flatten(-2)  # [B, H, N, d*d]: value v_j k_j^T per token
    vtk = (v.unsqueeze(-1) * tk.unsqueeze(-2)).flatten(-2)  # [B, H, N, d*d]: v_j tk_j^T
    vals = torch.cat([v, tv, k, tk, vk, vtk], dim=-1)  # [B, H, N, 4d + 2d^2]
    A = attn(q, k, vals)  # one attention call on all value sets
    Av, Atv, Ak, Atk = A[..., :d], A[..., d:2 * d], A[..., 2 * d:3 * d], A[..., 3 * d:4 * d]
    Avk = A[..., 4 * d:4 * d + d * d].unflatten(-1, (d, d))  # [B, H, N, d, d]
    Avtk = A[..., 4 * d + d * d:].unflatten(-1, (d, d))
    term_score = (Avk @ tq.unsqueeze(-1)).squeeze(-1) + (Avtk @ q.unsqueeze(-1)).squeeze(-1)  # [B, H, N, d]
    mean_score = (tq * Ak).sum(-1, keepdim=True) + (q * Atk).sum(-1, keepdim=True)  # [B, H, N, 1]
    return Atv + s * term_score - s * mean_score * Av


q, k, v, tq, tk, tv = (torch.randn(B, H, N, d, dtype=dt, requires_grad=True) for _ in range(6))
_, t_ref = torch.func.jvp(attn, (q, k, v), (tq, tk, tv))
t_dec = tangent_decomposed(q, k, v, tq, tk, tv)
print("tangent max abs diff:", (t_ref - t_dec).abs().max().item())

# reverse-over-forward: gradient of a scalar of the tangent w.r.t. all six inputs
w = torch.randn_like(t_ref)
g_ref = torch.autograd.grad((t_ref * w).sum(), (q, k, v, tq, tk, tv))
g_dec = torch.autograd.grad((t_dec * w).sum(), (q, k, v, tq, tk, tv))
print("gradient max abs diff:", max((a - b).abs().max().item() for a, b in zip(g_ref, g_dec)))
