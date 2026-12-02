"""Heterogeneous quadruplet loss and the low-resolution degradation used for training pairs."""

from __future__ import annotations

import pytest
import torch

from suprear.data.celeba_lrhr import make_lr
from suprear.losses import hql_loss


def test_hql_is_zero_when_positive_is_at_anchor_and_negatives_are_far():
    anchor = torch.zeros(2, 8)
    positive = torch.zeros(2, 8)
    far = torch.full((2, 8), 10.0)
    assert float(hql_loss(anchor, positive, far, far)) == pytest.approx(0.0)


def test_hql_penalises_a_positive_that_is_farther_than_a_negative():
    anchor = torch.zeros(2, 8)
    near_negative = torch.full((2, 8), 0.1)
    far_positive = torch.full((2, 8), 5.0)
    assert float(hql_loss(anchor, far_positive, near_negative, near_negative)) > 0.0


def test_make_lr_keeps_hr_size_but_removes_detail():
    torch.manual_seed(0)
    hr = torch.rand(2, 3, 64, 64)
    lr = make_lr(hr, scale=4)
    # Down- then up-sampled: same size as HR, but high-frequency detail is smoothed away.
    assert lr.shape == hr.shape
    assert float(lr.std()) < float(hr.std())
