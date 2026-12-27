import pytest
import torch
import torchneat.nn as mn

from gatelab.evolve import Settings, train
from gatelab.models import MODELS, BinaryStepper
from gatelab.tasks import multiplexer, xor


def test_xor_truth_table():
    split = xor().train
    assert split.x.tolist() == [[-1, -1], [-1, 1], [1, -1], [1, 1]]
    assert split.y.tolist() == [-1, 1, 1, -1]


def test_xor_variations():
    task = xor(inputs=3, base=3, distractors=2, repeats=2)
    assert task.train.x.shape == (54, 5)
    assert set(task.train.y.tolist()) == {-1.0, 0.0, 1.0}
    assert task.train.relevant.sum(1).eq(3).all()
    assert torch.equal(task.train.x[:, :3], task.test.x[:, :3])


def test_multiplexer():
    split = multiplexer(select=1).train
    assert split.x.shape == (8, 3)
    chosen = torch.where(split.x[:, 0] < 0, split.x[:, 1], split.x[:, 2])
    assert torch.equal(split.y, chosen)
    assert split.relevant.sum(1).eq(2).all()


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("gate_at", ["input", "embed"])
def test_model_shapes(name, gate_at):
    model = MODELS[name](3, hidden=8, layers=2, gate={}, gate_at=gate_at, norm=True, levels=3)
    output, gains = model(torch.randn(1, 5, 3))
    assert output.shape == (1, 5)
    assert gains.shape == (1, 5, 3 if gate_at == "input" else 8)


def test_stepper_levels():
    values = BinaryStepper(1, 3)(torch.tensor([[-9.0, -9.0], [-9.0, 9.0], [9.0, 9.0]]))
    assert values.flatten().tolist() == [-1.0, 0.0, 1.0]


def test_ste_matches_hard_without_gradients():
    hard, ste = mn.Gate(4, mode="hard", margin=0.0), mn.Gate(4, mode="ste", margin=0.0)
    for name in ("gate_bias", "gate_gain"):
        getattr(ste, name).data.copy_(getattr(hard, name).data)
    x = torch.randn(1, 16, 4)
    with torch.no_grad():
        assert torch.equal(hard.eval()(x), ste.eval()(x))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("gate", [None, {"static": True}, {"noise": 0.5, "dynamic_mode": "linear"}])
def test_short_run(model, gate, tmp_path):
    settings = Settings(model=model, genomes=32, generations=2, storage=str(tmp_path))
    result = train(multiplexer(), gate, settings)
    assert len(result.history) == 2
    assert result.outputs.shape == (8,)
    assert (result.gains is None) == (gate is None)
