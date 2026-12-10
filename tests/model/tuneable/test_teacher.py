import pytest
import torch

from model.tuneable.adapter import Adapter
from model.tuneable.teacher import Teacher


@pytest.fixture(scope="module")
def teacher() -> Teacher:
    """Random-weight DINOv3 ViT-S/16 (weights=None never downloads)."""
    return Teacher(weights=None)


def test_token_grid_shape_non_square(teacher):
    tokens = teacher(torch.rand(2, 3, 48, 80))
    assert tokens.shape == (2, 3, 5, 384)
    assert tokens.dtype == torch.float32


def test_frozen_and_no_graph(teacher):
    assert not any(p.requires_grad for p in teacher.parameters())
    assert not teacher(torch.rand(1, 3, 32, 32)).requires_grad


def test_stays_in_eval_mode(teacher):
    teacher.train()
    assert not teacher.training and not teacher.net.training


def test_rejects_size_not_divisible_by_16(teacher):
    with pytest.raises(AssertionError):
        teacher(torch.rand(1, 3, 40, 48))


def test_tokens_feed_the_adapter(teacher):
    assert Adapter(384)(teacher(torch.rand(2, 3, 48, 80))).shape == (2, 3, 48, 80)
