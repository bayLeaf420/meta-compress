"""Smoke check of kl_codelength against the closed form in training.typ, zero at the prior, and gradient flow."""
import math

import torch

from model.tuneable.losses import kl_codelength

torch.manual_seed(0)
mu = torch.randn(2, 3, 4, 5, requires_grad=True)
sig = (torch.rand(2, 3, 4, 5) + 0.1).requires_grad_()
mu_p, sig_p = 0.2, 1.5
bits = kl_codelength(mu, sig, mu_p, sig_p)
doc = (math.log(sig_p) - sig.log() + (sig ** 2 + (mu - mu_p) ** 2) / (2 * sig_p ** 2) - 0.5).flatten(1).sum(1) / math.log(2)
print("shape", tuple(bits.shape))  # expect (2,)
print("matches doc formula", torch.allclose(bits, doc))
print("zero at prior", torch.allclose(kl_codelength(torch.full((1, 3, 4, 5), mu_p), torch.full((1, 3, 4, 5), sig_p),
                                                    mu_p, sig_p), torch.zeros(1), atol=1e-6))
bits.sum().backward()
print("grads finite", bool(torch.isfinite(mu.grad).all() and torch.isfinite(sig.grad).all()))
