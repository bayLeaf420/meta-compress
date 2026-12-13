"""Does the Stage A setup train the adapter? Print requires_grad and grad norms of adapter and teacher after one backward."""
import torch
import scripts.sanity_stage_a as S
from model.tuneable.losses import tuneable_loss

torch.manual_seed(0)
net = S.TuneableCodec(S.DEC, None, lam=100.0, beta=0.0001)
params = [p for p in net.parameters() if p.requires_grad]
print("adapter params in optimiser:", all(any(p is q for q in params) for p in net.adapter.parameters()))
print("teacher params in optimiser:", any(any(p is q for q in params) for p in net.teacher.parameters()))
tuneable_loss(net(torch.rand(2, 3, 64, 64)), None).backward()
g = [p.grad.norm().item() for p in net.adapter.parameters() if p.grad is not None]
print(f"adapter tensors with grad: {len(g)} of {len(list(net.adapter.parameters()))}, max grad norm {max(g):.3g}")
