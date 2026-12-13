# Smoke check for the n-step rollout in TuneableCodec.forward on a tiny codec, n in [2, 3], 2 images of 32x48.
# Expected: keys and [2] shapes, finite values, enc_dist all zero, every encoder and decoder parameter gets a grad.
cd "$(dirname "$0")/.." || exit 1
PYTHONPATH=. .venv/bin/python - <<'PY'
import torch
from model.tuneable.net import TuneableCodec
from tests.model.tuneable.test_net import DEC

torch.manual_seed(0)
net = TuneableCodec(DEC, lam=100.0, beta=0.1, n_min=2, n_max=3)
out = net(torch.rand(2, 3, 32, 48))
print({k: [round(v, 3) for v in out[k].tolist()] for k in out})
print("finite:", all(torch.isfinite(v).all().item() for v in out.values()), " enc_dist zero:", (out["enc_dist"] == 0).all().item())
(out["codelength"] + out["lam"] * out["dec_dist"]).sum().backward()
print("grads reach enc, dec:", all(p.grad is not None for p in net.enc.parameters()), all(p.grad is not None for p in net.dec.parameters()))
PY
