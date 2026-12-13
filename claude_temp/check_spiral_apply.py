"""Check SelfAttention.apply_rope with spiral tables: registers untouched, norms kept, q.k depends only on offset."""
import torch

from model.tuneable.layers.attention import SelfAttention
from model.tuneable.layers.spiral_rope import SpiralRopeTables

torch.manual_seed(0)
p, D, H, W, R = 16, 64, 6, 5, 2
tab = SpiralRopeTables(D, patch_size=p, min_period=32.0, max_period=4096.0, max_tokens=256)
rope = tab(H=H, W=W)
attn = SelfAttention(D, num_heads=1)

v = torch.randn(D)
q = v.expand(1, 1, R + H * W, D).clone()  # same vector at every token
qr, kr = attn.apply_rope(q, q.clone(), rope)
print("registers unchanged", torch.equal(qr[..., :R, :], q[..., :R, :]))
print("norms kept", torch.allclose(qr.norm(dim=-1), q.norm(dim=-1), atol=1e-5))

g = qr[0, 0, R:].view(H, W, D)  # rotated copies of v on the grid
d1 = g[0, 0] @ g[2, 1]  # offset (2, 1)
d2 = g[3, 2] @ g[5, 3]  # same offset, shifted origin
d3 = g[0, 0] @ g[1, 3]  # different offset
print("same offset same dot", torch.allclose(d1, d2, atol=1e-4), d1.item(), d2.item())
print("other offset differs", not torch.allclose(d1, d3, atol=1e-4), d3.item())
