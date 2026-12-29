import torch

from model.tuneable.conditioning import BlockModulation, Conditioner, SharedModulation, modulate

D = 64
FULL = ("r", "t", "lam", "mode")


def test_c_shape_search_and_full():
    r, t = torch.tensor([0.0, 0.3, 0.1]), torch.tensor([1.0, 0.5, 0.1])  # r <= t
    assert Conditioner(D, ("r", "t"))(r, t).shape == (3, D)
    lam, mode = torch.tensor([0.01, 1.0, 100.0]), torch.tensor([0, 0, 1])
    assert Conditioner(D, FULL)(r, t, lam, mode).shape == (3, D)


def test_lam_ignored_when_lossless():
    cond = Conditioner(D, FULL)
    r, t = torch.tensor([0.25, 0.25]), torch.tensor([0.5, 0.5])
    mode = torch.tensor([0, 1])  # sample 0 lossy, sample 1 lossless
    c_lo = cond(r, t, torch.tensor([0.01, 0.01]), mode)
    c_hi = cond(r, t, torch.tensor([100.0, 0.0]), mode)  # lam 0 would give log(0) = -inf if not masked
    assert torch.isfinite(c_hi).all()
    torch.testing.assert_close(c_lo[1], c_hi[1])  # lossless: same c for any lam
    assert not torch.allclose(c_lo[0], c_hi[0])  # lossy: lam changes c


def test_shared_modulation_zero_at_init():
    c = Conditioner(D, FULL)(torch.rand(3), torch.rand(3), torch.rand(3) + 0.1, torch.tensor([0, 1, 0]))
    s = SharedModulation(D)(c)
    assert s.shape == (3, 6 * D)
    assert torch.equal(s, torch.zeros_like(s))


def test_block_modulation_slices_at_init():
    shared = torch.randn(2, 6 * D)
    chunks = shared.chunk(6, dim=-1)  # shift1, scale1, gate1, shift2, scale2, gate2
    for n, first, want in [(6, 0, chunks), (3, 3, chunks[3:]), (2, 0, chunks[:2])]:  # attn, conv FFN, output head
        got = BlockModulation(D, n, first)(shared)
        assert len(got) == n
        for g, w in zip(got, want):
            torch.testing.assert_close(g, w)


def test_modulate():
    x = torch.randn(2, 5, D)
    zero, one = torch.zeros(2, D), torch.ones(2, D)
    torch.testing.assert_close(modulate(x, zero, zero), x)
    torch.testing.assert_close(modulate(x, one, one), 2 * x + 1)


def test_conditioning_tokens_shape_and_lossless_mask():
    cond = Conditioner(D, FULL, tokens=True)
    r, t = torch.tensor([0.0, 0.3]), torch.tensor([1.0, 0.5])
    lam, mode = torch.tensor([1.0, 1.0]), torch.tensor([0, 1])  # sample 1 lossless
    c, tokens = cond.forward_with_tokens(r, t, lam, mode)
    assert c.shape == (2, D)
    assert tokens.shape == (2, 12, D)  # 4 each for r, t, lam
    assert torch.equal(tokens[1, 8:], torch.zeros_like(tokens[1, 8:]))  # lambda tokens masked for lossless
    assert not torch.allclose(tokens[0, 8:], torch.zeros_like(tokens[0, 8:]))
