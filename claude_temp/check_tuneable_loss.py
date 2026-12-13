"""Smoke check of tuneable_loss on hand-picked per-image terms."""
import torch

from model.tuneable.losses import tuneable_loss

out = {"codelength": torch.tensor([10.0, 20.0]), "dec_dist": torch.tensor([1.0, 2.0]), "enc_dist": torch.tensor([3.0, 4.0]),
       "lam": torch.tensor([100.0, 100.0]), "beta": torch.tensor([0.1, 0.1])}
# per image: 10 + 100 * (1 + 0.3) = 140, 20 + 100 * (2 + 0.4) = 260; mean 200
print("loss", tuneable_loss(out, None).item())  # expect 200.0
