import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

pytest.importorskip("torchneat")

from functional.train import run
from functional.variants import VARIANTS


@pytest.mark.parametrize("name", ["baseline", "dynamic", "embed"])
def test_short_run(name, tmp_path):
    result = run("context", VARIANTS[name], dict(genomes=8, generations=2, records=64, batch=32, dim=8), str(tmp_path))
    assert 0.0 <= result["accuracy"] <= 1.0
    assert ("open" in result) == (name != "baseline")
