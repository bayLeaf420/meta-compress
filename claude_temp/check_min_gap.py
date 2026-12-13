"""min_gap 0.05: rollout interior times stay <= 0.95, decoder t >= 0.05; loss terms at n = 24 with and without it."""
import torch
import model.tuneable.net as netmod
from model.tuneable.net import TuneableCodec

dec_net = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=32, head_dim=32, layer_types=["attn"], dw_kernel=3,
               ffn_ratio=1.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"], freq_dim=32)
seen = {"r": [], "t_d": []}
orig_enc, orig_dec = netmod.encoder_velocity, netmod.decoder_distortion
netmod.encoder_velocity = lambda enc, s, tg, r, t, *a, **k: (seen["r"].append(r), orig_enc(enc, s, tg, r, t, *a, **k))[1]
netmod.decoder_distortion = lambda dec, x, e, r, t, *a, **k: (seen["t_d"].append(t), orig_dec(dec, x, e, r, t, *a, **k))[1]
x = torch.rand(16, 3, 32, 32)
for gap in (0.0, 0.05):
    torch.manual_seed(0)
    net = TuneableCodec(dec_net=dec_net, lam=10.0, beta=0.0, n_min=24, n_max=24, alpha=0.1, gamma=0.1, min_gap=gap)
    seen = {"r": [], "t_d": []}
    with torch.no_grad():
        out = net(x)
    r, t = torch.cat(seen["r"]), torch.cat(seen["t_d"])
    print(f"min_gap {gap}: max r {r.max():.3f}, min decoder t {t.min():.4f}; velocity KL max {out['kl_velocity_bpp'].max():.1f} bpp, "
          f"dec_dist max {out['dec_dist'].max():.3g}")
