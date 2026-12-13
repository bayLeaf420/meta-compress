"""Smoke check of TuneableCodec's alpha / gamma: gamma = 1 matches the old rate, and the rate is linear in gamma."""
import torch
from model.tuneable.net import TuneableCodec

dec_net = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=32, head_dim=32, layer_types=["attn"], dw_kernel=3,
               ffn_ratio=1.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"], freq_dim=32)
x = torch.rand(2, 3, 32, 32)
torch.manual_seed(0)
net = TuneableCodec(dec_net=dec_net, lam=10.0, beta=0.0, n_min=2, n_max=2)
out = {}
for a, g in [(1.0, 1.0), (1.0, 0.0), (1.0, 0.1), (0.1, 0.1)]:
    net.alpha, net.gamma = a, g
    torch.manual_seed(1)  # same eps, rollout grid, noise and decoder times for every setting
    out[(a, g)] = net(x)
    print(f"alpha {a}, gamma {g}: codelength {[round(v, 1) for v in out[(a, g)]['codelength'].tolist()]}, "
          f"dec_dist {[round(v, 1) for v in out[(a, g)]['dec_dist'].tolist()]}")
c = {g: out[(1.0, g)]["codelength"] for g in (1.0, 0.0, 0.1)}
print("rate at gamma 0.1 = 0.9 rate(0) + 0.1 rate(1):", torch.allclose(c[0.1], 0.9 * c[0.0] + 0.1 * c[1.0], rtol=1e-4))
print("dec_dist unchanged by gamma:", torch.allclose(out[(1.0, 1.0)]["dec_dist"], out[(1.0, 0.1)]["dec_dist"]))
