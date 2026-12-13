# Smoke check for TuneableCodec.compile on a tiny codec with backend="aot_eager" (dynamo + AOTAutograd joint graph,
# no inductor codegen, so cheap on the laptop; inductor itself is not run here). Runs n = 1..3 forward+backward.
# Expected: compiled codelength/dec_dist match eager (max|diff| < 1e-3 relative), grads reach enc and dec,
# graph breaks listed, and unique graphs do not grow with n after the first step.
cd "$(dirname "$0")/.." || exit 1
PYTHONPATH=. .venv/bin/python - <<'PY'
import torch, torch._dynamo
from torch._dynamo.utils import counters
from model.tuneable.net import TuneableCodec
from tests.model.tuneable.test_net import DEC

torch.manual_seed(0)
net = TuneableCodec(DEC, lam=100.0, beta=0.1, n_min=1, n_max=3)
x = torch.rand(2, 3, 32, 48)
eager = {}
for n in (1, 2, 3):
    net.n_min = net.n_max = n
    torch.manual_seed(n); eager[n] = net(x)
net.compile(backend="aot_eager")
for n in (1, 2, 3):
    net.n_min = net.n_max = n
    torch.manual_seed(n); out = net(x)
    rel = max(((out[k] - eager[n][k]).abs() / eager[n][k].abs()).max().item() for k in ("codelength", "dec_dist"))
    net.zero_grad(); (out["codelength"] + out["lam"] * out["dec_dist"]).sum().backward()
    ok = all(p.grad is not None for p in net.enc.parameters()) and all(p.grad is not None for p in net.dec.parameters())
    print(f"n={n}  max rel diff vs eager={rel:.2e}  grads reach enc, dec: {ok}  unique graphs: {counters['stats']['unique_graphs']}")
print("graph breaks:", dict(counters["graph_break"]))
PY
