"""Compiled vs eager TuneableCodec (gpu_small config) on CPU: same loss and gradient norm for the same draws."""
import time
import torch
from hydra import compose, initialize
from omegaconf import OmegaConf
from model.tuneable.net import TuneableCodec

initialize(version_base=None, config_path="../config")
c = compose("default", overrides=["job=gpu_small", "working_dir=."])
torch.manual_seed(0)
net = TuneableCodec(**OmegaConf.to_container(c.model.tuneable))
net.n_min = net.n_max = 2
x = torch.rand(2, 3, 64, 64)


def step():
    """One forward + backward; returns (summed loss terms, grad norm)."""
    net.zero_grad()
    torch.manual_seed(1)
    out = net(x)
    loss = (out["codelength"] + out["lam"] * out["dec_dist"]).mean()
    loss.backward()
    return loss.item(), torch.norm(torch.stack([p.grad.norm() for p in net.parameters() if p.grad is not None])).item()


eager = step()
net.compile()
t0 = time.time(); compiled = step(); t1 = time.time(); again = step(); t2 = time.time()
print(f"eager    loss {eager[0]:.4f} grad norm {eager[1]:.4f}")
print(f"compiled loss {compiled[0]:.4f} grad norm {compiled[1]:.4f} (first call {t1 - t0:.0f} s, second {t2 - t1:.1f} s)")
print(f"relative diff loss {abs(compiled[0] - eager[0]) / abs(eager[0]):.2e}, grad {abs(compiled[1] - eager[1]) / eager[1]:.2e}")
