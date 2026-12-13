# Smoke check for encoder_velocity: on the straight path (state = zeta_r, tangent = eps - x), a + B * xi must equal
# encoder_distortion's V (same forward value; sg only changes gradients). Expected: max|diff| < 1e-4, and finite
# encoder grads from a loss on (a, B) (no stop-gradient), printed as "grads finite: True".
cd "$(dirname "$0")/.." || exit 1
PYTHONPATH=. .venv/bin/python - <<'EOF'
import torch
from model.tuneable import losses
from model.tuneable.codec import Encoder
from tests.model.tuneable.test_losses import NET

torch.manual_seed(0)
enc = Encoder(NET)
for p in enc.parameters():  # zero-init heads would make the check trivial
    torch.nn.init.normal_(p, std=0.05)
B_, H = 2, 16
x, eps, xi = torch.rand(B_, 3, H, H), torch.randn(B_, 3, H, H), torch.randn(B_, 3, H, H)
r, t = torch.tensor([0.2, 0.5]), torch.tensor([0.7, 0.6])
zeta = r.view(-1, 1, 1, 1) * eps + (1 - r.view(-1, 1, 1, 1)) * x

captured = {}
orig_jvp = losses.jvp
def spy(f, primals, tangents, has_aux=False):
    out = orig_jvp(f, primals, tangents, has_aux=has_aux)
    u, du = out[0], out[1]
    captured["V"] = u - (t - r).view(-1, 1, 1, 1) * du
    return out
losses.jvp = spy
lam, mode = torch.tensor([0.1, 1.0]), torch.tensor([0, 0])
losses.encoder_distortion(enc, x, eps, r, t, xi, lam, mode)
losses.jvp = orig_jvp

a, Bv, mu, sigma = losses.encoder_velocity(enc, zeta, eps - x, r, t, lam, mode)
print("shapes:", tuple(a.shape), tuple(Bv.shape))
print("max|diff|:", (a + Bv * xi - captured["V"]).abs().max().item())
(a.pow(2).sum() + Bv.pow(2).sum()).backward()
print("grads finite:", all(torch.isfinite(p.grad).all().item() for p in enc.parameters() if p.grad is not None))
EOF
