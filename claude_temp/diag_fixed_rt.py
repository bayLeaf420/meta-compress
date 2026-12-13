"""Find which loss term first goes non-finite in Stage A with (r, t) fixed at (0, 1)."""
import sys; sys.argv = ["x", "--fixed_rt"]
import torch, scripts.sanity_stage_a as S
from model.tuneable.losses import tuneable_loss
from torch.nn.utils import clip_grad_norm_
a = S.argparse.Namespace(manifest="inputs/manifest_sanity.jsonl", root="inputs/data", dino_weights=None, n=8, size=64,
                         lr=1e-3, lam=1000.0, beta=0.1, seed=0, fixed_rt=True)
torch.manual_seed(0)
S.net_mod.sample_rt = lambda B, device=None, **kw: (torch.zeros(B), torch.ones(B), torch.zeros(B, dtype=torch.bool))
x = S.fixed_batch(a.manifest, a.root, a.n, a.size)
net = S.TuneableCodec(S.DEC, None, lam=a.lam, beta=a.beta)
params = [p for p in net.parameters() if p.requires_grad]
opt = torch.optim.Adam(params, lr=a.lr)
for step in range(60):
    opt.zero_grad(); out = net(x); tuneable_loss(out, None).backward()
    gn = clip_grad_norm_(params, 1.0)
    print(step, {k: f"{out[k].mean().item():.4g}" for k in S.TERMS}, f"gnorm {gn.item():.3g}")
    if not torch.isfinite(gn):
        bad = [n for n, p in net.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        print("nonfinite grads in", len(bad), "params, e.g.", bad[:4]); break
    opt.step()
