"""How much the conditioner's lam embedding varies over lam in [0.1, 1000], against t over [0, 1].

Sinusoidal features are weight-free; post-MLP uses the Stage A conditioner at init (seed 0). Metric: mean distance
of the embedding over 64 log-spaced inputs from their mean, divided by the mean embedding norm (relative spread),
and the cosine similarity between the two ends of the range.
"""
import math
import torch
from omegaconf import OmegaConf
from model.tuneable.embed import ScalarEmbedding
from model.tuneable.net import TuneableCodec


def stats(e: torch.Tensor) -> str:
    spread = (e - e.mean(0)).norm(dim=1).mean() / e.norm(dim=1).mean()
    cos = torch.nn.functional.cosine_similarity(e[:1], e[-1:]).item()
    return f"relative spread {spread:.3f}, cos(end, end) {cos:.3f}"


lam_in = 1000 * (torch.logspace(-1, 3, 64).log() - math.log(0.1)) / math.log(1e4)  # what the conditioner now feeds
t_in = torch.linspace(0, 1, 64) * 1000  # times are scaled by 1000
f = ScalarEmbedding.timestep_embedding
print("sinusoid  lam:", stats(f(lam_in, 256)), "|  t:", stats(f(t_in, 256)))
args = lam_in[:, None] * torch.exp(-math.log(10000) * torch.arange(128) / 128)[None]
moved = ((args.max(0).values - args.min(0).values) > math.pi / 2).sum().item()
print(f"sinusoid  lam: {moved} of 128 frequencies turn by more than a quarter cycle over the range")
torch.manual_seed(0)
kw = OmegaConf.to_container(OmegaConf.load("config/sanity_stage_a.yaml").tuneable)
cond = TuneableCodec(**kw).dec.net.conditioner
with torch.no_grad():
    print("post-MLP  lam:", stats(cond.lam_embedder(lam_in)), "|  t:", stats(cond.t_embedder(t_in)))
    c_lam = torch.stack([cond(torch.tensor([0.3]), torch.tensor([0.6]), torch.tensor([l]), torch.tensor([0]))[0]
                         for l in torch.logspace(-1, 3, 64)])
    c_t = torch.stack([cond(torch.tensor([0.0]), torch.tensor([float(t)]), torch.tensor([10.0]), torch.tensor([0]))[0]
                       for t in torch.linspace(0, 1, 64)])
    print("full c    vary lam (r,t fixed):", stats(c_lam), "|  vary t (lam fixed):", stats(c_t))
