import math

import torch
import torch.nn as nn
from omegaconf import open_dict

from model.model import Model, rd_loss, rd_terms
from tests.test_case import ProjectTestCase
from utils.train_model import train_model


class Stub(nn.Module):
    """Net_arch-shaped dict with fixed mse (3 bpp distortion proxy) and bpp 0.5; w gives the optimizer a parameter."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B = x.size(0)
        mse = torch.full((B,), 3 * 4 / (2 * math.pi * math.e) / 255**2) + 0 * self.w  # [B]
        return {"mse": mse, "bpp": torch.full((B,), 0.5) + 0 * self.w, "lambdas": torch.full((B,), 100.0)}


class RecordingWriter:
    """Records (name, step, value) instead of sending to wandb."""

    def __init__(self):
        self.calls = []

    def logging_with_step(self, value, step, name):
        self.calls.append((name, step, value))


class TestTrainTerms(ProjectTestCase):
    def setup_method(self, method):
        super().setup_method()
        self.cfg.train.compile = False
        self.cfg.dist.gpus = 0
        self.batches = [(torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8))]

    def _run(self, interval, terms_f):
        """One epoch of one batch; returns the recorded writer calls."""
        self.cfg.log.summary_interval = interval
        model = Model(self.cfg, Stub(), rd_loss, terms_f=terms_f)
        writer = RecordingWriter()
        train_model(self.cfg, model, self.batches, writer)
        return writer.calls

    def test_train_terms_logged(self):
        calls = self._run(1, rd_terms)
        terms = {n: (s, v) for n, s, v in calls if n.startswith("train_terms/")}
        loss_step = next(s for n, s, _ in calls if n == "train_loss")
        assert set(terms) == {"train_terms/bpp", "train_terms/distortion_bpp"}
        assert terms["train_terms/bpp"][1] == 0.5
        assert abs(terms["train_terms/distortion_bpp"][1] - 3.0) < 1e-5
        assert {s for s, _ in terms.values()} == {loss_step} == {1}

    def test_train_terms_follow_interval(self):
        calls = self._run(2, rd_terms)
        assert not [n for n, _, _ in calls if n.startswith("train_terms/")]

    def test_no_terms_without_terms_f(self):
        calls = self._run(1, None)
        names = [n for n, _, _ in calls]
        assert not [n for n in names if n.startswith("train_terms/")]
        assert "train_loss" in names

    def test_rounding_state_uses_inclusive_num_epoch(self):
        with open_dict(self.cfg):
            self.cfg.num_epoch = 8
            self.cfg.model = {"rounding_schedule": [[2, 1.0], [2, 0.5], [1, 0.25]], "rounding_hard_epochs": 2}
        net = Stub()
        model = Model(self.cfg, net, rd_loss, terms_f=None)
        for epoch, expected in ((6, ("soft", 0.25)), (7, ("hard", 0.0))):
            model.epoch = epoch
            train_model(self.cfg, model, self.batches, None)
            assert (net.rounding_mode, net.temperature) == expected
