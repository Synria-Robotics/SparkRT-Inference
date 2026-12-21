"""Public API, config, and documentation contract tests."""

from __future__ import annotations

import builtins
import inspect
import json
from pathlib import Path
import sys

import pytest

import sparkrt
from sparkrt.__main__ import main as cli_main
from sparkrt.config import ActRuntimeConfig, BackendConfig, RuntimeConfig
from sparkrt.config.loader import load_runtime_config
from sparkrt.io.checkpoint import (
    _build_pi05_weight_map,
    _pi05_weight_key_candidates,
    load_policy_handle,
    load_robot_io_from_checkpoint,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_policy_does_not_accept_unknown_kwargs() -> None:
    signature = inspect.signature(sparkrt.load_policy)
    assert not any(
        param.kind is inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    )
    assert "expected_type" in signature.parameters
    assert "preset" in signature.parameters
    assert "temporal_ensemble_coeff" in signature.parameters

    agent_signature = inspect.signature(sparkrt.from_sparkmind_agent)
    assert "temporal_ensemble_coeff" in agent_signature.parameters


def test_distribution_and_package_data_are_sparkrt() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text()
    assert 'name = "SparkRT"' in pyproject
    assert 'include = ["sparkrt*"]' in pyproject
    assert 'sparkrt = ["config/presets/*.yaml"]' in pyproject


def test_builtin_preset_yaml_files_are_present() -> None:
    preset_dir = REPO_ROOT / "sparkrt" / "config" / "presets"
    assert (preset_dir / "latency.yaml").exists()
    assert (preset_dir / "quality.yaml").exists()
    assert (preset_dir / "memory.yaml").exists()


def test_dependency_light_runtime_config_defaults_to_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPARKRT_BACKEND", raising=False)
    assert BackendConfig().kind == "eager"
    assert ActRuntimeConfig().temporal_ensemble_coeff is None
    assert RuntimeConfig().backend.kind == "eager"
    assert RuntimeConfig().act.temporal_ensemble_coeff is None
    assert RuntimeConfig.from_env().backend.kind == "eager"


def test_act_temporal_ensemble_config_override() -> None:
    cfg = RuntimeConfig().with_changes(temporal_ensemble_coeff=0.01)
    assert cfg.act.temporal_ensemble_coeff == 0.01
    assert cfg.pi05.num_steps is None


def test_preset_loader_points_to_optional_extra_when_omegaconf_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name == "omegaconf":
            raise ImportError("blocked for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(ImportError, match=r"sparkrt\[presets\]"):
        load_runtime_config("latency")


def test_builtin_preset_loads_when_extra_is_available() -> None:
    pytest.importorskip("omegaconf")
    cfg = RuntimeConfig.from_preset("latency", temporal_ensemble_coeff=0.02)
    assert cfg.backend.kind == "torchcompile"
    assert cfg.act.temporal_ensemble_coeff == 0.02
    assert cfg.pi05.num_steps == 6


def test_docs_do_not_treat_load_policy_as_inference_session() -> None:
    text = "\n".join(
        [
            (REPO_ROOT / "docs" / "python_sdk.md").read_text(encoding="utf-8"),
            (REPO_ROOT / "docs" / "python_sdk_en.md").read_text(encoding="utf-8"),
            (REPO_ROOT / "docs" / "INTEGRATION.md").read_text(encoding="utf-8"),
        ]
    )
    assert "session = sparkrt.load_policy" not in text
    assert "self.session = sparkrt.load_policy" not in text
    assert "session.select_action(warmup_obs)" not in text
    assert "backend-compiled Regions" in text


def test_expected_type_mismatch_fails_before_heavy_sparkmind_import(tmp_path: Path) -> None:
    bundle = tmp_path / "pretrained_model"
    bundle.mkdir()
    (bundle / "config.json").write_text(json.dumps({"type": "pi05"}), encoding="utf-8")
    (bundle / "model.safetensors").write_bytes(b"")

    with pytest.raises(ValueError, match="expected_type"):
        load_policy_handle(str(tmp_path), expected_type="act")


def test_infer_cli_requires_explicit_model(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["sparkrt", "infer", "--checkpoint", "missing-bundle"])

    with pytest.raises(SystemExit) as error:
        cli_main()

    assert error.value.code == 2
    assert "required: --model" in capsys.readouterr().err


def test_infer_cli_rejects_conflicting_model_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"type": "pi05"}), encoding="utf-8")
    (tmp_path / "model.safetensors").touch()
    monkeypatch.setattr(sys, "argv", ["sparkrt", "infer", "--model", "act", "--checkpoint", str(tmp_path)])
    monkeypatch.setattr(sparkrt, "load_policy", lambda *a, **kw: pytest.fail("must reject before loading the model"))

    with pytest.raises(SystemExit) as error:
        cli_main()

    assert error.value.code == 1
    assert "--model act does not match checkpoint type pi05" in capsys.readouterr().err


def test_infer_cli_leaves_new_model_types_to_the_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"type": "future_policy"}), encoding="utf-8")
    (tmp_path / "model.safetensors").touch()
    monkeypatch.setattr(sys, "argv", [
        "sparkrt", "infer", "--model", "future_policy", "--checkpoint", str(tmp_path),
        "--images-dir", str(tmp_path), "--state", "0",
    ])

    def reject_unsupported(checkpoint, *, expected_type, device):
        assert expected_type == "future_policy"
        raise ValueError("runtime does not support future_policy")

    monkeypatch.setattr(sparkrt, "load_policy", reject_unsupported)
    with pytest.raises(SystemExit) as error:
        cli_main()

    assert error.value.code == 1
    assert "runtime does not support future_policy" in capsys.readouterr().err


def test_robot_io_metadata_loads_from_step_or_pretrained_root(tmp_path: Path) -> None:
    bundle = tmp_path / "pretrained_model"
    bundle.mkdir()
    (bundle / "config.json").write_text(json.dumps({"type": "act"}), encoding="utf-8")
    (bundle / "model.safetensors").write_bytes(b"")
    robot_io = {
        "robot": "alicia",
        "arm_mode": "single_arm",
        "gripper_range": [0, 1000],
    }
    (bundle / "robot_io.json").write_text(json.dumps(robot_io), encoding="utf-8")

    assert load_robot_io_from_checkpoint(tmp_path) == robot_io
    assert load_robot_io_from_checkpoint(bundle) == robot_io


def test_pi05_weight_names_map_to_installed_vision_layout() -> None:
    vision_source = (
        "paligemma_with_expert.paligemma.model.vision_tower."
        "embeddings.patch_embedding.weight"
    )
    vision_target = (
        "paligemma_with_expert.paligemma.model.vision_tower.vision_model."
        "embeddings.patch_embedding.weight"
    )
    source = [vision_source, "model.action_time_mlp_in.weight"]
    targets = {vision_target, "time_mlp_in.weight"}

    mapping = _build_pi05_weight_map(source, targets)

    assert vision_target in _pi05_weight_key_candidates(vision_source)
    assert mapping[vision_source] == vision_target
    assert mapping[source[1]] == "time_mlp_in.weight"


def test_pi05_weight_mapping_rejects_incomplete_checkpoint() -> None:
    with pytest.raises(RuntimeError, match="missing=1"):
        _build_pi05_weight_map(["action_in_proj.weight"], {"action_in_proj.bias"})
