"""Frozen-dataclass runtime configuration contract.

Runtime settings can be imported without torch, SparkMind2 or OmegaConf.
Use ``from_env`` to load settings from environment variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

__all__ = [
    "ActRuntimeConfig",
    "Pi05RuntimeConfig",
    "BackendConfig",
    "RuntimeConfig",
    "PRESETS_DIR",
]

PRESETS_DIR: Path = Path(__file__).parent / "presets"

# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActRuntimeConfig:
    """Knobs for ACT inference.

    :param temporal_ensemble_coeff: Optional ACT temporal-ensemble coefficient.
        ``None`` keeps the checkpoint's own ``Trainer.temporal_ensemble_coeff``
        behavior. A numeric value explicitly enables support for temporal
        ensembling with that coefficient.
    """

    temporal_ensemble_coeff: Optional[float] = None

    def __post_init__(self) -> None:
        if self.temporal_ensemble_coeff is not None:
            object.__setattr__(
                self,
                "temporal_ensemble_coeff",
                float(self.temporal_ensemble_coeff),
            )

    @classmethod
    def from_env(cls) -> "ActRuntimeConfig":
        """Build from ``SPARKRT_ACT_TEMPORAL_ENSEMBLE_COEFF`` when present."""
        raw = os.environ.get("SPARKRT_ACT_TEMPORAL_ENSEMBLE_COEFF", "").strip()
        return cls(temporal_ensemble_coeff=float(raw) if raw else None)


@dataclass(frozen=True)
class Pi05RuntimeConfig:
    """Knobs that control how the Pi0.5 flow-matching loop runs at inference.

    All values have defaults matching the checkpoint's training config so the
    adapter works correctly with zero explicit configuration.

    :param num_steps: Number of Euler denoising steps.  ``None`` = read from
        the checkpoint ``config.json`` (recommended; checkpoint-specific).
    :param schedule: Timestep schedule.  ``"uniform"`` = original linear; any
        ``"powerN.M"`` string (e.g. ``"power1.5"``) = right-shifted distribution
        that concentrates more network evaluations near ``t=0``.
    :param solver: ODE solver.  Only ``"euler"`` is implemented; ``"ab2"`` is
        reserved for future Adams–Bashforth multistep.
    :param attn_impl: Attention implementation forwarded to PaliGemma / expert
        Gemma layers.  Defaults to ``"eager"``. Set ``"sdpa"`` to use scaled dot
        product attention.
    :param readonly_prefix_cache: Control the read-only prefix KV optimisation.
        ``"auto"`` = on for cudagraph, off for torchcompile (compile increases
        numeric drift slightly when combined). ``"on"``/``"off"`` force it.
    """

    num_steps: Optional[int] = None  # None → from checkpoint
    schedule: str = "uniform"
    solver: str = "euler"
    attn_impl: str = "eager"
    readonly_prefix_cache: str = "auto"

    def __post_init__(self) -> None:
        if self.num_steps is not None and self.num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {self.num_steps}")
        valid_schedules = {"uniform", "power1.5", "power2.0"}
        if self.schedule not in valid_schedules:
            raise ValueError(
                f"schedule must be one of {sorted(valid_schedules)}, got {self.schedule!r}"
            )
        if self.solver != "euler":
            raise NotImplementedError(
                f"solver {self.solver!r} not implemented; only 'euler' is supported"
            )
        valid_cache = {"auto", "on", "off", "1", "0", "true", "false", "yes", "no"}
        if self.readonly_prefix_cache.lower() not in valid_cache:
            raise ValueError(
                f"readonly_prefix_cache must be one of {sorted(valid_cache)}, "
                f"got {self.readonly_prefix_cache!r}"
            )

    @classmethod
    def from_env(cls) -> "Pi05RuntimeConfig":
        """Build from ``SPARKRT_PI05_*`` and ``SPARKRT_ATTN_IMPL`` environment variables."""
        num_steps: Optional[int] = None
        raw = os.environ.get("SPARKRT_PI05_NUM_STEPS", "").strip()
        if raw:
            num_steps = int(raw)

        return cls(
            num_steps=num_steps,
            schedule=os.environ.get("SPARKRT_PI05_SCHEDULE", "uniform").strip().lower(),
            solver=os.environ.get("SPARKRT_PI05_SOLVER", "euler").strip().lower(),
            attn_impl=os.environ.get("SPARKRT_ATTN_IMPL", "eager").strip().lower(),
            readonly_prefix_cache=os.environ.get(
                "SPARKRT_READONLY_PREFIX_CACHE", "auto"
            ).strip().lower(),
        )


@dataclass(frozen=True)
class BackendConfig:
    """Execution backend selection + tuning.

    :param kind: Backend name: ``"eager"``, ``"cudagraph"``, or
        ``"torchcompile"`` / ``"compile"``.
    :param compile_mode: ``torch.compile`` mode passed to
        :class:`~sparkrt.backends.TorchCompileBackend`.  ``None`` = read from
        ``SPARKRT_COMPILE_MODE`` env or default ``"max-autotune-no-cudagraphs"``.
    :param warmup_steps: Number of side-stream warmup iterations before CUDA
        graph capture.
    """

    kind: str = "eager"
    compile_mode: Optional[str] = None
    warmup_steps: int = 3

    def __post_init__(self) -> None:
        valid = {"eager", "cudagraph", "torchcompile", "compile"}
        if self.kind.lower() not in valid:
            raise ValueError(
                f"backend kind must be one of {sorted(valid)}, got {self.kind!r}"
            )


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuntimeConfig:
    """Top-level runtime configuration passed to :func:`sparkrt.load_policy` /
    :func:`sparkrt.from_sparkmind_agent`.

    :param backend: Execution backend config.
    :param act: ACT-specific inference knobs.
    :param pi05: Pi0.5-specific inference knobs (ignored for ACT).
    :param device: Torch device string (e.g. ``"cuda"``).  ``None`` = auto.
    :param preset: Name of the preset this config was loaded from (informational
        only; does not change behaviour after construction).
    """

    backend: BackendConfig = field(default_factory=BackendConfig)
    act: ActRuntimeConfig = field(default_factory=ActRuntimeConfig)
    pi05: Pi05RuntimeConfig = field(default_factory=Pi05RuntimeConfig)
    device: Optional[str] = None
    preset: Optional[str] = None

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_env(cls) -> "RuntimeConfig":
        """Build entirely from environment variables."""
        return cls(
            backend=BackendConfig(
                kind=os.environ.get("SPARKRT_BACKEND", "eager").strip().lower(),
                compile_mode=os.environ.get("SPARKRT_COMPILE_MODE") or None,
            ),
            act=ActRuntimeConfig.from_env(),
            pi05=Pi05RuntimeConfig.from_env(),
            device=os.environ.get("SPARKRT_DEVICE") or None,
        )

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "RuntimeConfig":
        """Load a named preset and optionally override individual leaf fields.

        Preset names: ``"default"``, ``"safe"``, ``"latency"``, ``"quality"``,
        ``"memory"``.  ``"default"`` and ``"safe"`` are aliases.

        Any keyword argument that matches a field name in
        :class:`ActRuntimeConfig`, :class:`Pi05RuntimeConfig`, or
        :class:`BackendConfig` is forwarded to the appropriate sub-config::

            cfg = RuntimeConfig.from_preset("latency", num_steps=8)
            cfg = RuntimeConfig.from_preset("quality", attn_impl="sdpa")
            cfg = RuntimeConfig.from_preset("memory", warmup_steps=5)
            cfg = RuntimeConfig.from_preset("quality", temporal_ensemble_coeff=0.01)

        :raises FileNotFoundError: If ``preset`` is not a built-in preset name
            and there is no matching YAML in the presets directory.
        :raises ImportError: If ``omegaconf`` is not installed (required to
            read YAML files).
        """
        from sparkrt.config.loader import load_runtime_config

        return load_runtime_config(preset=preset, overrides=overrides)

    def with_changes(self, **overrides: Any) -> "RuntimeConfig":
        """Return a new :class:`RuntimeConfig` with individual fields replaced.

        Supports flat dot-notation for nested fields::

            cfg2 = cfg.with_changes(num_steps=6, kind="torchcompile")

        Supported override keys and where they land:

        - ``backend.*`` fields: ``kind``, ``compile_mode``, ``warmup_steps``
        - ``act.*`` fields: ``temporal_ensemble_coeff``
        - ``pi05.*`` fields: ``num_steps``, ``schedule``, ``solver``,
          ``attn_impl``, ``readonly_prefix_cache``
        - ``device``
        """
        backend_fields = {f.name for f in BackendConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        act_fields = {f.name for f in ActRuntimeConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        pi05_fields = {f.name for f in Pi05RuntimeConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]

        backend_kw = {k: v for k, v in overrides.items() if k in backend_fields}
        act_kw = {k: v for k, v in overrides.items() if k in act_fields}
        pi05_kw = {k: v for k, v in overrides.items() if k in pi05_fields}
        top_kw = {
            k: v
            for k, v in overrides.items()
            if k not in backend_fields | act_fields | pi05_fields
        }

        new_backend = replace(self.backend, **backend_kw) if backend_kw else self.backend
        new_act = replace(self.act, **act_kw) if act_kw else self.act
        new_pi05 = replace(self.pi05, **pi05_kw) if pi05_kw else self.pi05
        return replace(self, backend=new_backend, act=new_act, pi05=new_pi05, **top_kw)
