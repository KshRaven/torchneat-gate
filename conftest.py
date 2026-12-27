"""Settings shown in the pytest header."""
from functional.info import TASK_INFO, TEST_INFO
from functional.train import DEFAULTS
from functional.variants import PRESET


def pytest_report_header(config):
    return [
        "tests:", *(f"  {name}: {text}" for name, text in TEST_INFO.items()),
        "tasks:", *(f"  {name}: {text}" for name, text in TASK_INFO.items()),
        "training defaults: " + " ".join(f"{k}={v}" for k, v in DEFAULTS.items()),
        "gate preset: " + " ".join(f"{k}={v}" for k, v in PRESET.items()),
    ]
