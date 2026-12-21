"""ACT temporal-ensemble config resolution tests."""

from __future__ import annotations

import types

import pytest

from sparkrt.api import _with_act_temporal_config
from sparkrt.config import ActRuntimeConfig, RuntimeConfig


def _agent(*, checkpoint_coeff=None):
    trainer = types.SimpleNamespace()
    if checkpoint_coeff is not None:
        trainer.temporal_ensemble_coeff = checkpoint_coeff

    return types.SimpleNamespace(
        model=types.SimpleNamespace(
            robot_state_feature=None,
            env_state_feature=None,
            use_dof_features=False,
        ),
        cfg=types.SimpleNamespace(
            Model=types.SimpleNamespace(
                type="act",
                output_features={"action": types.SimpleNamespace(shape=(3,))},
                input_features={},
                chunk_size=5,
                n_action_steps=2,
            ),
            Trainer=trainer,
        ),
        image_features={},
    )


def test_api_defaults_act_temporal_coeff_only_when_explicitly_enabled():
    agent = _agent()

    cfg = _with_act_temporal_config(
        agent,
        RuntimeConfig(),
        use_temporal_ensemble=None,
        temporal_ensemble_coeff=None,
    )
    assert cfg.act.temporal_ensemble_coeff is None

    cfg = _with_act_temporal_config(
        agent,
        RuntimeConfig(),
        use_temporal_ensemble=True,
        temporal_ensemble_coeff=None,
    )
    assert cfg.act.temporal_ensemble_coeff == 0.01


def test_api_explicit_act_temporal_coeff_overrides_checkpoint_config():
    cfg = _with_act_temporal_config(
        _agent(checkpoint_coeff=0.2),
        RuntimeConfig(),
        use_temporal_ensemble=True,
        temporal_ensemble_coeff=0.03,
    )
    assert cfg.act.temporal_ensemble_coeff == 0.03


def test_act_adapter_uses_runtime_coeff_over_checkpoint_coeff():
    pytest.importorskip("sparkmind.data.constants")
    from sparkrt.adapters.act_adapter import ACTAdapter

    adapter = ACTAdapter(
        _agent(checkpoint_coeff=0.2),
        config=ActRuntimeConfig(temporal_ensemble_coeff=0.03),
    )

    assert adapter.capabilities.supports_temporal_ensemble is True
    assert adapter._ensemble_coeff == 0.03


def test_act_adapter_falls_back_to_checkpoint_coeff():
    pytest.importorskip("sparkmind.data.constants")
    from sparkrt.adapters.act_adapter import ACTAdapter

    adapter = ACTAdapter(_agent(checkpoint_coeff=0.2), config=ActRuntimeConfig())

    assert adapter.capabilities.supports_temporal_ensemble is True
    assert adapter._ensemble_coeff == 0.2
