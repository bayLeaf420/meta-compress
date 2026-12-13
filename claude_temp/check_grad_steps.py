"""Smoke check of grad_steps: None equals grad_steps >= n, partial runs give finite terms and gradients, and are lighter."""
import time
import torch
from model.tuneable.net import TuneableCodec

dec_net = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=32, head_dim=32, layer_types=["attn"], dw_kernel=3,
               ffn_ratio=1.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"], freq_dim=32)
torch.manual_seed(0)
net = TuneableCodec(dec_net=dec_net, lam=10.0, beta=0.0, n_min=6, n_max=6)
x = torch.rand(2, 3, 32, 32)


def run(grad_steps):
    """Forward + backward with fixed draws; returns (codelength, dec_dist, grad norm, seconds)."""
    net.grad_steps = grad_steps
    net.zero_grad()
    torch.manual_seed(1)
    t0 = time.time()
    out = net(x)
    (out["codelength"] + out["lam"] * out["dec_dist"]).mean().backward()
    g = torch.norm(torch.stack([p.grad.norm() for p in net.parameters() if p.grad is not None]))
    missing = [n for n, p in net.named_parameters() if p.requires_grad and p.grad is None]
    return out["codelength"], out["dec_dist"], g.item(), time.time() - t0, missing


full, same = run(None), run(6)
print("grad_steps None vs 6 (= n): codelength equal", torch.equal(full[0], same[0]), "| dec_dist equal",
      torch.equal(full[1], same[1]), "| grad norm", round(full[2], 2), round(same[2], 2))
for gs in (None, 2, 1):
    c, d, g, sec, missing = run(gs)
    print(f"grad_steps {gs}: codelength {[round(v) for v in c.tolist()]}, dec_dist {[round(v) for v in d.tolist()]}, "
          f"grad norm {g:.1f}, {sec:.2f} s, params without grad: {missing}")
