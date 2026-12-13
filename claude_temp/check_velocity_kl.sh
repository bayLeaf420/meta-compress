# Smoke check for velocity_kl against training.typ Step 4, written out by hand, with mu_p = 0.3, sigma_p = 1.5 and
# some negative B. Expected: shape (2,), max|diff| < 1e-3 bits, and equal to kl_codelength(mu, sigma) when a = mu - x,
# B = sigma (the r = t = 0 case), printed as "r=t=0 diff" < 1e-3 (float32 rounding of the shift).
cd "$(dirname "$0")/.." || exit 1
PYTHONPATH=. .venv/bin/python - <<'EOF'
import math
import torch
from model.tuneable.losses import kl_codelength, velocity_kl

torch.manual_seed(0)
mu_p, sigma_p = 0.3, 1.5
a, B, x = torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8), torch.rand(2, 3, 8, 8)
kl = velocity_kl(a, B, x, mu_p, sigma_p)
ref = (math.log(sigma_p) - B.abs().log() + (B ** 2 + (a + x - mu_p) ** 2) / (2 * sigma_p ** 2) - 0.5)
ref = ref.flatten(1).sum(1) / math.log(2)  # [B, C, H, W] -> [B] bits, Step 4 by hand
print("shape:", tuple(kl.shape))
print("max|diff| vs Step 4:", (kl - ref).abs().max().item())
mu, sigma = torch.randn(2, 3, 8, 8), torch.rand(2, 3, 8, 8) + 0.1
print("r=t=0 diff:", (velocity_kl(mu - x, sigma, x) - kl_codelength(mu, sigma)).abs().max().item())
EOF
# Floor check (added with delta): at B = 0 the KL is finite and per element equals ln(sigma_p/delta) + ... ; the
# gradient wrt B at B = 0 is 0 and at B = delta has magnitude ~ 1/(2 delta) nats. Expected: "B=0 finite: True".
PYTHONPATH=. .venv/bin/python - <<'EOF2'
import torch
from model.tuneable.losses import velocity_kl
B = torch.tensor([0.0, 1e-5, 1e-3]).view(3, 1, 1, 1).requires_grad_()
kl = velocity_kl(torch.zeros(3, 1, 1, 1), B, torch.zeros(3, 1, 1, 1))
kl.sum().backward()
print("B=0 finite:", torch.isfinite(kl).all().item(), " KL bits at B=0, 1e-5, 1e-3:", [round(v, 2) for v in kl.tolist()])
print("dKL/dB bits:", [f"{v:.3g}" for v in B.grad.flatten().tolist()])
EOF2
