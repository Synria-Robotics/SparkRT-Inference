"""Optional config loader: reads preset YAML files and applies overrides.

This module requires ``omegaconf`` (a dev/eval dependency), which is NOT a
runtime requirement.  It is imported **only** by scripts and dev tooling — never
by the hot inference path.  If ``omegaconf`` is missing, a clear
:class:`ImportError` is raised pointing the user to the install step.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from sparkrt.config.runtime import (
    ActRuntimeConfig,
    PRESETS_DIR,
    BackendConfig,
    Pi05RuntimeConfig,
    RuntimeConfig,
)

__all__ = ["load_runtime_config", "list_presets"]


def list_presets() -> list[str]:
    """Return the names of all built-in presets (without ``.yaml`` suffix)."""
    return sorted(p.stem for p in PRESETS_DIR.glob("*.yaml"))


def load_runtime_config(
    preset: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    *,
    config_path: Optional[Path] = None,
) -> RuntimeConfig:
    """Load a :class:`RuntimeConfig` from a preset name and/or YAML file.

    :param preset: Built-in preset name (``"latency"``, ``"default"``, …) or a
        path to a custom ``.yaml`` file.  ``None`` = start from the
        dependency-light :class:`RuntimeConfig` defaults.
    :param overrides: Flat dict of field overrides (e.g.
        ``{"num_steps": 6, "kind": "torchcompile"}``).  These are applied after
        the YAML is loaded and take precedence over everything.
    :param config_path: Explicit path to a YAML file; overrides ``preset``.
    :raises ImportError: If ``omegaconf`` is not installed.
    :raises FileNotFoundError: If ``preset`` resolves to no known YAML file.
    """
    try:
        from omegaconf import OmegaConf
    except ImportError as exc:
        raise ImportError(
            "omegaconf is required to load YAML config presets.  "
            "Install the preset extra with:  pip install 'sparkrt[presets]'\n"
            "Alternatively, construct RuntimeConfig directly from code:\n"
            "    from sparkrt.config import RuntimeConfig\n"
            "    cfg = RuntimeConfig.from_env()\n"
        ) from exc

    # Resolve YAML path
    yaml_path: Optional[Path] = config_path
    if yaml_path is None and preset is not None:
        preset_clean = preset.strip().lower()
        # Handle aliases
        if preset_clean in {"default", "safe"}:
            preset_clean = "default"
        candidate = PRESETS_DIR / f"{preset_clean}.yaml"
        if not candidate.exists():
            # Allow the user to pass an arbitrary file path as the preset name
            candidate2 = Path(preset)
            if candidate2.exists():
                yaml_path = candidate2
            else:
                available = list_presets()
                raise FileNotFoundError(
                    f"No preset YAML found for {preset!r}.  "
                    f"Available built-in presets: {available}.  "
                    f"Checked: {candidate}"
                )
        else:
            yaml_path = candidate

    # Load base YAML (or start empty)
    if yaml_path is not None:
        raw = OmegaConf.load(yaml_path)
        cfg_dict = OmegaConf.to_container(raw, resolve=True)
    else:
        cfg_dict = {}

    assert isinstance(cfg_dict, dict)

    # Apply overrides (flat keys forwarded to with_changes)
    flat_overrides: Dict[str, Any] = {}
    if overrides:
        flat_overrides.update(overrides)

    # Build sub-configs
    backend_raw = cfg_dict.pop("backend", {}) or {}
    act_raw = cfg_dict.pop("act", {}) or {}
    pi05_raw = cfg_dict.pop("pi05", {}) or {}
    device = cfg_dict.pop("device", None)
    loaded_preset = cfg_dict.pop("preset", preset)

    # Merge flat overrides into sub-configs
    backend_fields = {f for f in BackendConfig.__dataclass_fields__}  # type: ignore[attr-defined]
    act_fields = {f for f in ActRuntimeConfig.__dataclass_fields__}  # type: ignore[attr-defined]
    pi05_fields = {f for f in Pi05RuntimeConfig.__dataclass_fields__}  # type: ignore[attr-defined]
    for k, v in list(flat_overrides.items()):
        if k in backend_fields:
            backend_raw[k] = v
        elif k in act_fields:
            act_raw[k] = v
        elif k in pi05_fields:
            pi05_raw[k] = v
        elif k == "device":
            device = v

    return RuntimeConfig(
        backend=BackendConfig(**backend_raw) if backend_raw else BackendConfig(),
        act=ActRuntimeConfig(**act_raw) if act_raw else ActRuntimeConfig(),
        pi05=Pi05RuntimeConfig(**pi05_raw) if pi05_raw else Pi05RuntimeConfig(),
        device=device,
        preset=loaded_preset,
    )
