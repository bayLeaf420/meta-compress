import math
import os

import pytest
import torch
import torch.nn as nn

from model.model import Model, rd_terms
from model.model_arch import Net_arch
from tests.test_case import ProjectTestCase


class TestModel(ProjectTestCase):
    @classmethod
    def setup_class(cls):
        cls.model_input = torch.rand(8, 1, 28, 28)
        cls.model_target = torch.randint(9, (8,))

    def setup_method(self, method):
        super(TestModel, self).setup_method()
        self.net = Net_arch(self.cfg)
        self.loss_f = nn.CrossEntropyLoss()
        self.model = Model(self.cfg, self.net, self.loss_f)

    def test_model(self):
        assert self.model.cfg == self.cfg
        assert self.model.net == self.net
        assert self.model.loss_f == self.loss_f

    def test_run_network(self):
        output = self.model.run_network(self.model_input.to(self.cfg.device))
        assert output.shape == self.model_target.shape + (10,)

    def test_optimize_parameters(self):
        self.model.optimize_parameters(
            self.model_input.to(self.cfg.device),
            self.model_target.to(self.cfg.device),
        )
        assert self.model.log.loss_v is not None

    def test_inference(self):
        output = self.model.inference(self.model_input.to(self.cfg.device))
        assert output.shape == self.model_target.shape + (10,)

    def test_save_load_network(self):
        local_net = Net_arch(self.cfg)
        self.loss_f = nn.MSELoss()
        local_model = Model(self.cfg, local_net, self.loss_f)

        self.model.save_network()
        save_filename = "%s_%d.pt" % (self.cfg.name, self.model.step)
        save_path = os.path.join(self.cfg.log.chkpt_dir, save_filename)
        self.cfg.load.network_chkpt_path = save_path

        assert os.path.exists(save_path) and os.path.isfile(save_path)

        local_model.load_network()
        parameters = zip(
            list(local_model.net.parameters()), list(self.model.net.parameters())
        )
        for load, origin in parameters:
            assert (load == origin).all()

    def test_save_load_state(self):
        local_net = Net_arch(self.cfg)
        self.loss_f = nn.MSELoss()
        local_model = Model(self.cfg, local_net, self.loss_f)

        self.model.save_training_state()
        save_filename = "%s_%d.state" % (self.cfg.name, self.model.step)
        save_path = os.path.join(self.cfg.log.chkpt_dir, save_filename)
        self.cfg.load.resume_state_path = save_path

        assert os.path.exists(save_path) and os.path.isfile(save_path)

        local_model.load_training_state()
        parameters = zip(
            list(local_model.net.parameters()), list(self.model.net.parameters())
        )
        for load, origin in parameters:
            assert (load == origin).all()
        assert local_model.epoch == self.model.epoch
        assert local_model.step == self.model.step


def _mse_for_var(var_8bit: float) -> float:
    """DCVC-style mse (summed over 3 channels, [0,1]^2 units) for a per-channel 8-bit variance."""
    return 3 * var_8bit / 255**2


def test_rd_terms_known_value():
    """Per-channel variance 4/(2*pi*e) gives 0.5*log2(4) = 1 bit per channel, 3 bpp."""
    mse = _mse_for_var(4 / (2 * math.pi * math.e))
    terms = rd_terms({"mse": torch.tensor([mse, mse]), "bpp": torch.tensor([0.2, 0.8])})
    assert terms["bpp"].dim() == 0 and terms["distortion_bpp"].dim() == 0
    assert terms["bpp"].item() == pytest.approx(0.5)
    assert terms["distortion_bpp"].item() == pytest.approx(3.0, abs=1e-5)


def test_rd_terms_psnr_slope():
    """+10 dB PSNR (mse / 10) lowers distortion_bpp by 3 * 0.5*log2(10)."""
    mse = _mse_for_var(50.0)
    before = rd_terms({"mse": torch.tensor([mse]), "bpp": torch.tensor([0.0])})["distortion_bpp"].item()
    after = rd_terms({"mse": torch.tensor([mse / 10]), "bpp": torch.tensor([0.0])})["distortion_bpp"].item()
    assert before - after == pytest.approx(1.5 * math.log2(10), abs=1e-5)


def test_rd_terms_mean_of_logs():
    """The batch reduction averages per-sample proxies, not the proxy of the mean mse."""
    mses = [_mse_for_var(2.0), _mse_for_var(200.0)]
    per_sample = [1.5 * math.log2(2 * math.pi * math.e * v) for v in (2.0, 200.0)]
    terms = rd_terms({"mse": torch.tensor(mses), "bpp": torch.tensor([0.0, 0.0])})
    assert terms["distortion_bpp"].item() == pytest.approx(sum(per_sample) / 2, abs=1e-5)
    assert terms["distortion_bpp"].item() != pytest.approx(1.5 * math.log2(2 * math.pi * math.e * 101.0), abs=1e-3)
