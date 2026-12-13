"""Smoke check of Adapter: output shape on a non-square grid, gradients reach every parameter, tokens stay local."""
import torch

from model.tuneable.adapter import Adapter

torch.manual_seed(0)
a = Adapter(dino_dim=384)
tok = torch.randn(2, 3, 5, 384, requires_grad=True)  # 3x5 DINOv3 patch grid
eps = a(tok)
print("shape", tuple(eps.shape))  # expect (2, 3, 48, 80)
eps.sum().backward()
print("all params have grad", all(p.grad is not None for p in a.parameters()))
# the output pixels of patch (1, 2) depend only on token (1, 2)
tok.grad = None
a(tok)[0, :, 16:32, 32:48].sum().backward()
nz = (tok.grad[0].abs().sum(-1) > 0).nonzero().tolist()
print("only token (1, 2) gets gradient", nz == [[1, 2]])
