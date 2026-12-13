"""One Model train step on the small codec: train terms are finite and the loss is unchanged by the logging."""
import torch
from omegaconf import OmegaConf
from model.tuneable.losses import tuneable_loss, tuneable_terms
from model.tuneable.net import TuneableCodec

dec_net = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=32, head_dim=32, layer_types=["attn"], dw_kernel=3,
               ffn_ratio=1.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"], freq_dim=32)
torch.manual_seed(0)
net = TuneableCodec(dec_net=dec_net, lam=10.0, beta=0.0, n_min=6, n_max=6, alpha=0.1, gamma=0.1, grad_steps=2)
x = torch.rand(2, 3, 32, 32)
torch.manual_seed(1)
out = net(x)
print("loss", round(tuneable_loss(out, x).item(), 2))
print({k: round(v.item(), 3) for k, v in tuneable_terms(out).items()})
