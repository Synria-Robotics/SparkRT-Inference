"""Policy wrapper for SparkMind2 eval loops that already run processors.

SparkMind2's LIBERO rollout path applies the policy preprocessor before calling
``policy.select_action`` and applies the postprocessor after the returned
model-space action. A regular :class:`sparkrt.session.InferenceSession` also owns
those two transforms, so plugging it directly into that rollout would normalize
and unnormalize twice.

This module provides the thin adapter needed for that boundary: the wrapped
session uses an identity processor and therefore expects already-policy-ready
batches and returns raw model-space actions.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from sparkrt.api import _build_session_from_agent
from sparkrt.config.runtime import RuntimeConfig
from sparkrt.processors.base import Processor
from sparkrt.session import InferenceSession


class IdentityProcessor(Processor):
    """Processor for call sites that already run policy pre/post transforms."""

    def preprocess(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        return obs

    def postprocess(self, action: Any) -> Any:
        return action


def make_preprocessed_session(
    agent: Any,
    *,
    backend: str = "eager",
    device: Optional[str] = None,
    use_temporal_ensemble: Optional[bool] = None,
    config: Optional[RuntimeConfig] = None,
) -> InferenceSession:
    """Build an :class:`InferenceSession` for already-preprocessed batches.

    Use this only inside eval / rollout code that has already called the
    SparkMind2 policy preprocessor and will call the policy postprocessor after
    action selection.
    """
    session, _ = _build_session_from_agent(
        agent,
        IdentityProcessor(),
        backend=backend,
        device=device,
        use_temporal_ensemble=use_temporal_ensemble,
        config=config,
    )
    return session


class PreprocessedRuntimePolicy:
    """SparkMind2-eval-compatible policy backed by a SparkRT session.

    The object intentionally exposes a small subset of the SparkMind2 policy
    surface: ``model``, ``reset()``, ``select_action()`` and
    ``predict_action_chunk()``. It also carries through ``preprocessor`` and
    ``postprocessor`` references from the source policy/handle so callers can
    pass them to SparkMind2's existing eval utilities unchanged.
    """

    def __init__(
        self,
        session: InferenceSession,
        *,
        source_policy: Any,
    ) -> None:
        self.session = session
        self.source_policy = source_policy
        self.model = source_policy.model
        self.cfg = getattr(source_policy, "cfg", None)
        self.preprocessor = getattr(source_policy, "preprocessor", None)
        self.postprocessor = getattr(source_policy, "postprocessor", None)

    @classmethod
    def from_sparkmind_agent(
        cls,
        agent: Any,
        *,
        backend: str = "eager",
        device: Optional[str] = None,
        use_temporal_ensemble: Optional[bool] = None,
        config: Optional[RuntimeConfig] = None,
    ) -> "PreprocessedRuntimePolicy":
        """Wrap an agent/handle for eval loops that already run processors."""
        return cls(
            make_preprocessed_session(
                agent,
                backend=backend,
                device=device,
                use_temporal_ensemble=use_temporal_ensemble,
                config=config,
            ),
            source_policy=agent,
        )

    def eval(self) -> "PreprocessedRuntimePolicy":
        self.model.eval()
        return self

    def train(self, mode: bool = True) -> "PreprocessedRuntimePolicy":
        self.model.train(mode)
        return self

    def reset(self, task: Optional[str] = None) -> None:
        self.session.reset(task=task)

    def select_action(self, batch: Dict[str, Any], *, noise: Any = None, **_: Any) -> Any:
        return self.session.select_action(batch, noise=noise)

    def predict_action_chunk(
        self,
        batch: Dict[str, Any],
        *,
        noise: Any = None,
        **_: Any,
    ) -> Any:
        return self.session.predict_chunk(batch, noise=noise)
