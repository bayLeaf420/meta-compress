import torch
from omegaconf import OmegaConf

from model.tuneable.losses import tuneable_loss
from model.tuneable.net import TuneableCodec
from utils.test_model import RD_LAMS, rd_area, test_model as run_test_pass  # renamed so pytest does not collect it as a test

DEC = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("r", "t", "lam", "mode"))
CFG = OmegaConf.create({"device": "cpu", "dist": {"gpus": 0}, "job_logging_cfg": {"version": 1}})


class StubModel:
    """The parts of Model that test_model touches."""

    def __init__(self, net, loss_f):
        self.net, self.loss_f, self.step, self.epoch = net, loss_f, 7, 0

    def inference(self, x):
        return self.net(x)

    def save_best(self, loss):
        self.best_loss = loss


class RecWriter:
    """Writer stand-in that records every logged scalar."""

    def __init__(self):
        self.logged = {}

    def logging_with_step(self, value, step, name):
        self.logged[name] = (value, step)


def loader():
    torch.manual_seed(0)
    return [(torch.rand(2, 3, 32, 48), torch.zeros(2)) for _ in range(2)]


def test_tuneable_net_logs_one_step_psnr_and_bpp():
    torch.manual_seed(0)
    net, data, w = TuneableCodec(DEC, None, 100.0, 0.1), loader(), RecWriter()
    run_test_pass(CFG, StubModel(net, tuneable_loss), data, w)
    assert set(w.logged) == {"test_loss", "test_one_step_psnr", "test_one_step_bpp", "test_rd_area"}
    assert all(step == 7 for _, step in w.logged.values())
    expected = [net.one_step(x) for x, _ in data]  # one_step is deterministic, so a rerun gives the same values
    for k in ("psnr", "bpp"):
        mean = sum(o[k].mean().item() for o in expected) / len(expected)
        assert abs(w.logged[f"test_one_step_{k}"][0] - mean) < 1e-4


def test_net_without_one_step_logs_only_loss():
    class Plain(torch.nn.Module):
        def forward(self, x):
            return x.mean()

    w = RecWriter()
    run_test_pass(CFG, StubModel(Plain(), lambda out, target: out), loader(), w)
    assert set(w.logged) == {"test_loss"}


def test_tuneable_test_loss_is_minus_rd_area_of_the_lam_sweep():
    torch.manual_seed(0)
    net, data, w = TuneableCodec(DEC, None, 100.0, 0.1), loader(), RecWriter()
    model = StubModel(net, tuneable_loss)
    run_test_pass(CFG, model, data, w)
    pts = [[net.one_step(x, float(lam)) for x, _ in data] for lam in RD_LAMS]  # [L][batches], deterministic rerun
    psnr = [sum(o["psnr"].mean().item() for o in row) / len(data) for row in pts]
    bpp = [sum(o["bpp"].mean().item() for o in row) / len(data) for row in pts]
    area = rd_area(bpp, psnr)
    assert abs(w.logged["test_rd_area"][0] - area) < 1e-4
    assert w.logged["test_loss"][0] == model.best_loss == -w.logged["test_rd_area"][0]  # save_best gets -area
