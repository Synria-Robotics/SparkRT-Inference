"""Run the example CLIs with fresh model caches and no hardware."""

from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(find_spec("sparkmind") is None, reason="requires the inference dependencies")
@pytest.mark.parametrize(("model", "steps"), [("act", 100), ("pi05", 50)])
def test_offline_demo(model, steps, tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "HF_HOME": str(tmp_path / "hf"),
        "TORCH_HOME": str(tmp_path / "torch"),
        "HF_HUB_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    result = subprocess.run(
        [sys.executable, f"examples/demo_{model}.py", "--device", "cpu", "--frames", "2"],
        cwd=root, env=env, text=True, capture_output=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    predictions = result.stdout.split(f"Action shape: ({steps}, 7)\n")
    assert len(predictions) == 3 and predictions[0] == ""
    for prediction in predictions[1:]:
        assert prediction.startswith("First action: [") and prediction.endswith("]\n")
        assert len(prediction.removeprefix("First action: [").removesuffix("]\n").split()) == 7
    assert "PASS | 2 frames" in result.stderr
