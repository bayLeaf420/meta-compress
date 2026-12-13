"""Smoke check of Teacher with random weights (no download): shape, frozen, eval kept, feeds the Adapter."""
import torch

from model.tuneable.adapter import Adapter
from model.tuneable.teacher import Teacher

torch.manual_seed(0)
teacher = Teacher(weights=None)
x = torch.rand(2, 3, 48, 80)
tok = teacher(x)
print("tokens", tuple(tok.shape), tok.dtype)  # expect (2, 3, 5, 384)
print("frozen", not any(p.requires_grad for p in teacher.parameters()))
teacher.train()
print("stays eval", not teacher.training and not teacher.net.training)
print("no grad graph", not tok.requires_grad)
print("adapter eps", tuple(Adapter(384)(tok).shape))  # expect (2, 3, 48, 80)
