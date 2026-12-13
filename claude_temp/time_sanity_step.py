"""Time and peak memory of one train step of the sanity.yaml codec at 256 px, n = n_max, for small batches."""
import resource, sys, time
import torch
from omegaconf import OmegaConf
from model.tuneable.losses import tuneable_loss
from model.tuneable.net import TuneableCodec

kw = OmegaConf.to_container(OmegaConf.load("config/job/sanity.yaml").model.tuneable)
kw["lam_range"] = tuple(kw["lam_range"])
torch.manual_seed(0)
net = TuneableCodec(**kw)
net.n_min = net.n_max  # worst case
print("params (M):", round(sum(p.numel() for p in net.parameters()) / 1e6, 2))
for bs in map(int, sys.argv[1:]):
    x = torch.rand(bs, 3, 256, 256)
    t0 = time.time()
    tuneable_loss(net(x), None).backward()
    net.zero_grad()
    print(f"batch {bs}: {time.time() - t0:.1f} s/step, peak RSS so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
