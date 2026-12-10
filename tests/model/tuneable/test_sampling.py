import torch

from model.tuneable.sampling import logit_normal, sample_rt


def test_r_le_t_and_in_open_unit_interval():
    torch.manual_seed(0)
    r, t, _ = sample_rt(10_000)
    assert r.shape == t.shape == (10_000,)
    assert (r <= t).all()
    assert ((r > 0) & (t < 1)).all()


def test_flow_matching_share_has_r_equal_t():
    torch.manual_seed(0)
    r, t, fm = sample_rt(1_000, data_proportion=0.75)
    assert fm.sum() == 750
    assert (r[fm] == t[fm]).all()
    assert (r[~fm] < t[~fm]).all()


def test_logit_normal_moments():
    torch.manual_seed(0)
    z = torch.logit(logit_normal(100_000, P_mean=-0.4, P_std=1.0))
    assert abs(z.mean().item() + 0.4) < 0.02
    assert abs(z.std().item() - 1.0) < 0.02
