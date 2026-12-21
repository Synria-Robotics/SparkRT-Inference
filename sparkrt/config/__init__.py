"""SparkRT runtime configuration.

Exports the frozen-dataclass contract that adapters, backends and sessions
consume. The config layer has **zero heavy dependencies** so it is importable
on the inference edge without Hydra/OmegaConf.

Quick-start
-----------
Use a preset by name (reads the bundled YAML; requires ``sparkrt[presets]``)::

    from sparkrt.config import RuntimeConfig
    cfg = RuntimeConfig.from_preset("latency")
    policy = sparkrt.load_policy(ckpt, config=cfg)

Override individual fields::

    cfg = RuntimeConfig.from_preset("latency", num_steps=8)

Programmatic construction (edge / no YAML)::

    from sparkrt.config import RuntimeConfig, ActRuntimeConfig, Pi05RuntimeConfig, BackendConfig
    cfg = RuntimeConfig(
        backend=BackendConfig(kind="cudagraph"),
        act=ActRuntimeConfig(temporal_ensemble_coeff=0.01),
        pi05=Pi05RuntimeConfig(num_steps=6, schedule="uniform"),
    )

Dev / CLI (requires ``omegaconf`` via the ``presets`` extra)::

    from sparkrt.config.loader import load_runtime_config
    cfg = load_runtime_config(preset="latency", overrides={"num_steps": 8})
"""

from sparkrt.config.runtime import (
    ActRuntimeConfig,
    BackendConfig,
    Pi05RuntimeConfig,
    RuntimeConfig,
)

__all__ = ["ActRuntimeConfig", "BackendConfig", "Pi05RuntimeConfig", "RuntimeConfig"]
