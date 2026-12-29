"""JVPAttn.fwd_dual (jvp_flash_attention) against math SDPA, under torch.func.jvp then backward, as the losses use it."""
import pytest
import torch
import torch.nn.functional as F
from torch.func import jvp
from torch.nn.attention import SDPBackend, sdpa_kernel

jfa = pytest.importorskip("jvp_flash_attention")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernel needs CUDA")

# gpu_small shapes: 4 heads of 64, 256 tokens (16 x 16 patches of a 256 px crop) + 4 registers
B, H, N, D = 2, 4, 260, 64


def math_attn(q, k, v):
    """Reference: PyTorch SDPA on the math kernel, which supports forward-mode AD."""
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v)


def jvp_then_grad(attn, inputs, tangents, w_out, w_tan):
    """(primal, tangent, grads of q, k, v) of a loss on both, the pattern of encoder_velocity / decoder_distortion."""
    leaves = [t.clone().requires_grad_(True) for t in inputs]
    out, tan = jvp(attn, tuple(leaves), tangents)  # [B, H, N, D] each
    ((out * w_out).sum() + (tan * w_tan).sum()).backward()
    return out.detach(), tan.detach(), [t.grad for t in leaves]


def rel_err(a, b):
    """||a - b|| / ||b||."""
    return ((a - b).norm() / b.norm()).item()


@pytest.mark.parametrize("terms", ["out", "tangent", "both"])  # which of the two the loss uses: locates a wrong grad
@pytest.mark.parametrize("dtype", [torch.float32])
def test_fwd_dual_matches_math_sdpa_in_value_tangent_and_grad(dtype, terms):
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v, tq, tk, tv, w_out, w_tan = (torch.randn(B, H, N, D, device="cuda", dtype=dtype, generator=g) for _ in range(8))
    w_out, w_tan = w_out * (terms != "tangent"), w_tan * (terms != "out")  # zero the unused term's weight
    ref = jvp_then_grad(math_attn, (q, k, v), (tq, tk, tv), w_out, w_tan)
    got = jvp_then_grad(lambda q_, k_, v_: jfa.JVPAttn.fwd_dual(q_, k_, v_), (q, k, v), (tq, tk, tv), w_out, w_tan)
    errs = {"out": rel_err(got[0], ref[0]), "tangent": rel_err(got[1], ref[1])}
    errs.update({f"grad_{n}": rel_err(a, b) for n, a, b in zip("qkv", got[2], ref[2])})
    print(terms, {n: f"{e:.2e}" for n, e in errs.items()})
    assert all(e < 1e-2 for e in errs.values()), errs  # Triton fp32 may run matmuls in TF32 (~1e-3 relative)
