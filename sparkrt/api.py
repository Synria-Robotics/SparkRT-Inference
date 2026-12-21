"""Public API: build :class:`Policy` handles from SparkMind2 policies."""

from __future__ import annotations

from typing import Any, Optional

from sparkrt.backends import make_backend
from sparkrt.config.runtime import BackendConfig, RuntimeConfig
from sparkrt.policy import Policy
from sparkrt.processors import SparkMindProcessor
from sparkrt.processors.base import Processor
from sparkrt.session import InferenceSession

__all__ = ["from_sparkmind_agent", "load_policy"]

_DEFAULT_ACT_TEMPORAL_ENSEMBLE_COEFF = 0.01


def _checkpoint_temporal_ensemble_coeff(agent: Any) -> Optional[float]:
    trainer_cfg = getattr(getattr(agent, "cfg", None), "Trainer", None)
    coeff = getattr(trainer_cfg, "temporal_ensemble_coeff", None)
    return None if coeff is None else float(coeff)


def _with_act_temporal_config(
    agent: Any,
    config: RuntimeConfig,
    *,
    use_temporal_ensemble: Optional[bool],
    temporal_ensemble_coeff: Optional[float],
) -> RuntimeConfig:
    """Resolve explicit ACT temporal-ensemble settings without changing defaults."""
    if temporal_ensemble_coeff is not None:
        return config.with_changes(temporal_ensemble_coeff=float(temporal_ensemble_coeff))
    if (
        use_temporal_ensemble is True
        and config.act.temporal_ensemble_coeff is None
        and _checkpoint_temporal_ensemble_coeff(agent) is None
    ):
        return config.with_changes(
            temporal_ensemble_coeff=_DEFAULT_ACT_TEMPORAL_ENSEMBLE_COEFF
        )
    return config


def _build_session_from_agent(
    agent: Any,
    processor: Processor,
    *,
    backend: str = "eager",
    device: Optional[str] = None,
    use_temporal_ensemble: Optional[bool] = None,
    temporal_ensemble_coeff: Optional[float] = None,
    config: Optional[RuntimeConfig] = None,
) -> tuple[InferenceSession, str]:
    """Build a runtime session from an agent-shaped SparkMind2 policy."""
    # Imported lazily so that ``sparkrt.core`` stays importable without SparkMind2.
    from sparkrt.adapters import ADAPTER_REGISTRY

    if config is None:
        config = RuntimeConfig(
            backend=BackendConfig(kind=backend),
            device=device,
        )

    model_type = str(agent.cfg.Model.type)
    if model_type == "act":
        config = _with_act_temporal_config(
            agent,
            config,
            use_temporal_ensemble=use_temporal_ensemble,
            temporal_ensemble_coeff=temporal_ensemble_coeff,
        )

    effective_device = config.device or device

    adapter_cls = ADAPTER_REGISTRY.get(model_type)
    if adapter_cls is None:
        raise ValueError(
            f"no runtime adapter for model type {model_type!r}; "
            f"registered: {sorted(ADAPTER_REGISTRY)}"
        )

    import inspect

    adapter_sig = inspect.signature(adapter_cls.__init__)
    if model_type == "act" and "config" in adapter_sig.parameters:
        adapter = adapter_cls(agent, config=config.act)
    elif "config" in adapter_sig.parameters:
        adapter = adapter_cls(agent, config=config.pi05)
    else:
        adapter = adapter_cls(agent)

    execution_backend = make_backend(
        config.backend.kind,
        device=effective_device,
        warmup_steps=config.backend.warmup_steps,
        compile_mode=config.backend.compile_mode,
    )
    return (
        InferenceSession(
            adapter,
            processor,
            execution_backend,
            use_temporal_ensemble=use_temporal_ensemble,
        ),
        model_type,
    )


def _policy_metadata_kwargs(
    agent: Any,
    *,
    config: RuntimeConfig,
    checkpoint_dir: Optional[str] = None,
    model_type: Optional[str] = None,
) -> dict[str, Any]:
    return {
        "model_type": model_type or str(agent.cfg.Model.type),
        "checkpoint_dir": checkpoint_dir or getattr(agent, "checkpoint_dir", None),
        "device": getattr(agent, "device", None) or config.device,
        "preset": config.preset,
        "backend": config.backend.kind,
        "robot_io": getattr(agent, "robot_io", None),
    }


def from_sparkmind_agent(
    agent: Any,
    *,
    backend: str = "eager",
    device: Optional[str] = None,
    use_temporal_ensemble: Optional[bool] = None,
    temporal_ensemble_coeff: Optional[float] = None,
    config: Optional[RuntimeConfig] = None,
) -> Policy:
    """Wrap an already-constructed SparkMind2 agent in a runtime :class:`Policy`.

    Pass an initialized ``ACTAgent`` or ``Pi05Agent``. The runtime reuses
    its model and processors and manages the action loop and execution backend.

    :param agent: A constructed SparkMind2 agent. ``agent.cfg.Model.type`` must
        be a key in :data:`sparkrt.adapters.ADAPTER_REGISTRY` (``"act"`` or
        ``"pi05"`` today).
    :param backend: Execution backend name (``"eager"``, ``"cudagraph"`` or
        ``"torchcompile"``).  Ignored when *config* is provided.
    :param device: Optional torch device string forwarded to the backend.
        Ignored when *config* is provided.
    :param use_temporal_ensemble: Override temporal ensembling (ACT only).
    :param temporal_ensemble_coeff: Optional ACT temporal-ensemble coefficient.
        When ``use_temporal_ensemble=True`` and no checkpoint/config coefficient
        exists, SparkRT defaults to ``0.01``.
    :param config: Optional :class:`~sparkrt.config.RuntimeConfig`.  When
        provided it takes precedence over *backend* and *device*.  Use
        :meth:`~sparkrt.config.RuntimeConfig.from_preset` to load a preset.
    :returns: A ready-to-use :class:`~sparkrt.policy.Policy`.
    :raises ValueError: If the agent's model type has no registered adapter.
    """
    if config is None:
        config = RuntimeConfig(
            backend=BackendConfig(kind=backend),
            device=device,
        )
    elif device is not None and config.device is None:
        config = config.with_changes(device=device)

    session, model_type = _build_session_from_agent(
        agent,
        SparkMindProcessor(agent.preprocessor, agent.postprocessor),
        backend=backend,
        device=device,
        use_temporal_ensemble=use_temporal_ensemble,
        temporal_ensemble_coeff=temporal_ensemble_coeff,
        config=config,
    )
    return Policy(session, **_policy_metadata_kwargs(agent, config=config, model_type=model_type))


def load_policy(
    checkpoint: str,
    *,
    backend: str = "eager",
    device: Optional[str] = None,
    expected_type: Optional[str] = None,
    preset: Optional[str] = None,
    model_type: Optional[str] = None,
    use_temporal_ensemble: Optional[bool] = None,
    temporal_ensemble_coeff: Optional[float] = None,
    config: Optional[RuntimeConfig] = None,
) -> Policy:
    """Load a policy directly from a checkpoint directory.

    Reconstructs the model and its pre/post processors from the checkpoint
    artifacts *without* the SparkMind2 Hydra/Trainer/dataset stack (see
    :func:`sparkrt.io.load_policy_handle`), then wraps the resulting handle the
    same way as :func:`from_sparkmind_agent`.

    :param checkpoint: Path to a ``pretrained_model`` checkpoint directory.
    :param backend: Execution backend name.  Ignored when *config* is provided.
    :param device: Optional torch device string.  Ignored when *config* is
        provided (use ``config.device`` instead).
    :param expected_type: Optional type guard; inferred ``config.json`` ``type``
        is authoritative.
    :param preset: Optional built-in preset name used when *config* is not provided.
    :param model_type: Back-compatible type guard alias for *expected_type*.
    :param use_temporal_ensemble: Override temporal ensembling (ACT only).
    :param temporal_ensemble_coeff: Optional ACT temporal-ensemble coefficient.
        When ``use_temporal_ensemble=True`` and no checkpoint/config coefficient
        exists, SparkRT defaults to ``0.01``.
    :param config: Optional :class:`~sparkrt.config.RuntimeConfig`.  When
        provided it takes precedence over *backend* and *device*.
    :return: A ready-to-use :class:`~sparkrt.policy.Policy`.
    """
    # Imported lazily so ``import sparkrt`` stays free of SparkMind2.
    from sparkrt.io import load_policy_handle

    if config is not None and preset is not None:
        raise ValueError("pass either config=... or preset=..., not both")
    if config is None and preset is not None:
        preset_overrides = {"device": device} if device is not None else {}
        config = RuntimeConfig.from_preset(preset, **preset_overrides)
    elif config is None:
        config = RuntimeConfig(
            backend=BackendConfig(kind=backend),
            device=device,
        )
    elif device is not None and config.device is None:
        config = config.with_changes(device=device)

    effective_device = config.device or device
    handle = load_policy_handle(
        checkpoint,
        device=effective_device,
        model_type=model_type,
        expected_type=expected_type,
    )
    return from_sparkmind_agent(
        handle,
        backend=backend,
        device=effective_device,
        use_temporal_ensemble=use_temporal_ensemble,
        temporal_ensemble_coeff=temporal_ensemble_coeff,
        config=config,
    )
