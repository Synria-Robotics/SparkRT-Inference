from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
import json

import pytest

from sparkrt.io import checkpoint


@pytest.mark.parametrize("class_name", ["Pi05Agent", "PI05Agent"])
def test_sparkmind_pi05_agent_class_supports_both_names(monkeypatch, class_name: str) -> None:
    expected = type("Agent", (), {})
    module = SimpleNamespace(**{class_name: expected})
    monkeypatch.setattr(checkpoint.importlib, "import_module", lambda _name: module)

    assert checkpoint._sparkmind_pi05_agent_class() is expected


def test_sparkmind_pi05_agent_class_rejects_missing_api(monkeypatch) -> None:
    monkeypatch.setattr(
        checkpoint.importlib,
        "import_module",
        lambda _name: SimpleNamespace(),
    )

    with pytest.raises(ImportError, match="Pi05Agent or PI05Agent"):
        checkpoint._sparkmind_pi05_agent_class()


@pytest.mark.parametrize(
    ("module_suffix", "function_name"),
    [
        ("trainers.pi_pretrained", "resolve_model_safetensors"),
        ("utils.pi_common", "resolve_pi_model_safetensors"),
    ],
)
def test_pi05_safetensors_resolver_supports_both_layouts(
    monkeypatch,
    module_suffix: str,
    function_name: str,
) -> None:
    expected = Path("/tmp/model.safetensors")

    def fake_import(module_name: str):
        if module_name.endswith(module_suffix):
            return SimpleNamespace(**{function_name: lambda _path: expected})
        raise ModuleNotFoundError(name=module_name)

    monkeypatch.setattr(checkpoint.importlib, "import_module", fake_import)

    assert checkpoint._resolve_pi05_model_safetensors("/tmp/checkpoint") == expected


@pytest.mark.parametrize(
    "train_config",
    [
        {"train": {"Trainer": {"maximum_steps": 10}}},
        {"policy": {"type": "pi05"}, "batch_size": 8},
    ],
)
def test_build_cfg_supports_legacy_and_flat_train_configs(
    tmp_path: Path,
    train_config: dict,
) -> None:
    (tmp_path / "train_config.json").write_text(json.dumps(train_config))
    (tmp_path / "config.json").write_text(
        json.dumps({"type": "pi05", "input_features": {}, "output_features": {}})
    )

    cfg = checkpoint._build_cfg(str(tmp_path))

    assert cfg.Model.type == "pi05"
    assert cfg.Model.image_features == {}


def test_rebuild_features_matches_sparkmind_runtime_enum() -> None:
    from sparkmind.utils.type_utils import FeatureType

    features = checkpoint._rebuild_features(
        {
            "observation.images.head": {"type": "VISUAL", "shape": [3, 224, 224]},
            "action": {"type": "ACTION", "shape": [7]},
        }
    )

    assert features["observation.images.head"].type is FeatureType.VISUAL
    assert features["action"].type is FeatureType.ACTION
    assert checkpoint._is_visual(features["observation.images.head"])


def test_materialize_pi05_runtime_buffers_prefers_sparkmind_helper(monkeypatch) -> None:
    calls = []
    module = SimpleNamespace(
        materialize_pi_runtime_buffers=lambda model, device: calls.append((model, device))
    )
    monkeypatch.setattr(checkpoint.importlib, "import_module", lambda _name: module)

    model = SimpleNamespace(named_modules=lambda: [])
    checkpoint._materialize_pi05_runtime_buffers(model, "cuda:0")

    assert calls == [(model, "cuda:0")]
