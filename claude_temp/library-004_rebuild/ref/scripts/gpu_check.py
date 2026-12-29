"""Check that torch sees a GPU and that a matmul on it matches the CPU result."""
import torch

print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
print(f"cuda available: {torch.cuda.is_available()}, devices: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    print(f"device 0: {torch.cuda.get_device_name(0)}")
    a = torch.randn(1024, 1024)
    b = torch.randn(1024, 1024)
    cpu = a @ b  # [1024, 1024] @ [1024, 1024] -> [1024, 1024]
    gpu = (a.cuda() @ b.cuda()).cpu()  # same matmul on device 0, copied back
    print(f"max |gpu - cpu|: {(gpu - cpu).abs().max().item():.2e}")
