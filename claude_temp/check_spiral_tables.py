"""Check SpiralRopeTables: shapes, and that factorised C, S match cos/sin of the direct fp64 angle."""
import math

import torch

from model.tuneable.layers.spiral_rope import SpiralRopeTables

p, D, K = 16, 64, 4
t = SpiralRopeTables(D, patch_size=p, min_period=32.0, max_period=4096.0, max_tokens=256, num_directions=K)
H, W = 7, 11
cy, sy, cx, sx = t(H=H, W=W)
print("shapes", tuple(cy.shape), tuple(cx.shape), cy.dtype)

C = cy[:, None] * cx[None] - sy[:, None] * sx[None]  # [H, W, K, M]
S = sy[:, None] * cx[None] + cy[:, None] * sx[None]

phi = torch.arange(K, dtype=torch.float64) * math.pi / K
per = 32.0 * (4096.0 / 32.0) ** (torch.arange(K * t.M, dtype=torch.float64) / (K * t.M - 1))
om = (2 * math.pi / per).view(t.M, K).T
y = (torch.arange(H, dtype=torch.float64) + 0.5) * p
x = (torch.arange(W, dtype=torch.float64) + 0.5) * p
ang = (x[None, :, None, None] * phi.cos()[:, None] + y[:, None, None, None] * phi.sin()[:, None]) * om
print("max |C - cos|", (C.double() - ang.cos()).abs().max().item())
print("max |S - sin|", (S.double() - ang.sin()).abs().max().item())
print("period range", per.min().item(), per.max().item())
