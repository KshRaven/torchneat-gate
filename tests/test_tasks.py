import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from functional.tasks import TASKS, make_task


@pytest.mark.parametrize("name", list(TASKS))
def test_shapes_and_seed(name):
    a, b = make_task(name, 64, seed=3), make_task(name, 64, seed=3)
    assert torch.equal(a.train.x, b.train.x) and torch.equal(a.train.y, b.train.y)
    assert a.train.x.shape == a.train.relevant.shape == (64, a.features)
    assert 0 <= int(a.train.y.min()) and int(a.train.y.max()) < a.classes


@pytest.mark.parametrize("name", list(TASKS))
def test_irrelevant_features_do_not_matter(name):
    """Every sample of a task depends on the same number of features."""
    split = make_task(name, 64).test
    assert split.relevant.sum(1).unique().numel() == 1
