"""Check whether the DyadicPWL2 forward (frexp + ldexp) backpropagates, and that the gradient is 2^-k."""
import torch

z = torch.tensor([0.3, -0.7, 1.5, -3.0, 5.0, 100.0], requires_grad=True)
abs_z = z.abs()
mantissa, exp = torch.frexp(abs_z)
print("exp dtype", exp.dtype, "mantissa requires_grad", mantissa.requires_grad)
k = (exp - 1).clamp(min=0)
out = torch.sign(z) * (k.to(z.dtype) + torch.ldexp(abs_z, -k))
out.sum().backward()
print("out ", out.detach().tolist())
print("grad", z.grad.tolist())
print("2^-k", (2.0 ** -k.float()).tolist())
