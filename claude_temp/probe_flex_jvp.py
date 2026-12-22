"""Probe whether FlexAttention supports torch.func.jvp (forward-mode AD) in the installed torch."""
import torch
from torch.nn.attention.flex_attention import flex_attention

print("torch", torch.__version__)
q, k, v = (torch.randn(1, 2, 16, 8) for _ in range(3))
tq, tk, tv = (torch.randn_like(q) for _ in range(3))
try:
    out, tout = torch.func.jvp(lambda a, b, c: flex_attention(a, b, c), (q, k, v), (tq, tk, tv))
    print("jvp ok, tangent shape", tuple(tout.shape))
except Exception as ex:
    print("jvp failed:", type(ex).__name__, str(ex).splitlines()[0][:300])
