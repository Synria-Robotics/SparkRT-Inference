"""ModelAdapter: declares *what* a model computes, independent of execution.

An adapter wraps a SparkMind2 ``nn.Module`` and exposes it as:

* a :class:`Capabilities` descriptor the session uses to drive a generic
  action loop (queue length, iterative or not, temporal ensemble, ...), and
* a set of named :class:`~sparkrt.core.region.Region` s plus a ``predict_chunk``
  orchestration that runs them through whichever backend is attached.

The backend handles kernel selection and CUDA graph capture. To add a
model, implement its adapter and processor using the existing session API.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from sparkrt.core.backend import ExecutionBackend
from sparkrt.core.region import Region


@dataclass(frozen=True)
class Capabilities:
    """Execution-shape facts the session needs, derived from model config.

    :param requires_prompt: Model consumes a language prompt (VLA). The
        processor must produce language tokens in the batch.
    :param is_iterative: ``predict_chunk`` runs an internal sampling loop
        (e.g. flow-matching denoising). Informational; the loop itself is owned
        by the adapter.
    :param num_inference_steps: Sampling-loop iterations (1 for single-shot
        models like ACT).
    :param chunk_size: Length of an action chunk the model predicts at once.
    :param n_action_steps: Actions consumed from each chunk before re-querying
        the model (the action-queue depth).
    :param action_dim: Dimensionality of a single environment action.
    :param supports_temporal_ensemble: Model/agent supports ACT-style temporal
        ensembling as an alternative to the action queue.
    :param camera_keys: Full observation keys for each camera the model
        consumes, in order (e.g. ``("observation.images.image", ...)``). Used by
        the SDK to map friendly camera names onto policy-format keys.
    :param state_dim: Dimensionality of the proprioceptive ``observation.state``
        vector, or ``0`` when the model takes no robot state.
    """

    requires_prompt: bool
    is_iterative: bool
    num_inference_steps: int
    chunk_size: int
    n_action_steps: int
    action_dim: int
    supports_temporal_ensemble: bool
    camera_keys: tuple[str, ...] = ()
    state_dim: int = 0


class ModelAdapter(abc.ABC):
    """Base class for model-specific runtime adapters.

    Lifecycle::

        adapter = SomeAdapter(agent)
        adapter.attach_backend(backend)        # compile regions once
        ctx = adapter.new_context()            # per-episode state (or None)
        chunk = adapter.predict_chunk(ctx, batch, noise=...)   # [B, chunk, A]
    """

    def __init__(self) -> None:
        self._compiled: Dict[str, Callable[..., Any]] = {}
        self._backend: Optional[ExecutionBackend] = None

    # -- declaration ------------------------------------------------------

    @property
    @abc.abstractmethod
    def capabilities(self) -> Capabilities:
        """Static execution-shape facts (see :class:`Capabilities`)."""

    @abc.abstractmethod
    def build_regions(self) -> Dict[str, Region]:
        """Return this model's regions keyed by name.

        Called once by :meth:`attach_backend`. Implementations should construct
        closures over the wrapped module here; they must not depend on the
        backend.
        """

    # -- wiring -----------------------------------------------------------

    def attach_backend(self, backend: ExecutionBackend) -> None:
        """Compile every declared region through ``backend`` and remember it."""
        self._backend = backend
        self._compiled = {
            name: backend.compile(region)
            for name, region in self.build_regions().items()
        }

    def region(self, name: str) -> Callable[..., Any]:
        """Look up a compiled region callable by name."""
        if not self._compiled:
            raise RuntimeError(
                "attach_backend() must be called before regions are used"
            )
        return self._compiled[name]

    # -- execution --------------------------------------------------------

    def new_context(self) -> Any:
        """Create per-episode state (e.g. reusable KV-cache buffers).

        Returns ``None`` for stateless models (ACT). Override for models that
        benefit from buffers persisting across :meth:`predict_chunk` calls.
        """
        return None

    @abc.abstractmethod
    def predict_chunk(
        self,
        ctx: Any,
        batch: Dict[str, Any],
        *,
        noise: Any = None,
    ) -> Any:
        """Run the model on a preprocessed batch, returning an action chunk.

        :param ctx: Value from :meth:`new_context` (may be ``None``).
        :param batch: Model-ready tensors from the processor (already
            normalized / tokenized / on-device).
        :param noise: Optional seeded noise for reproducible stochastic
            sampling (used by parity checks). Ignored by deterministic models.
        :return: Action chunk tensor of shape ``[B, chunk_size, action_dim]``.
        """

    def make_ensembler(self) -> Any:
        """Return a temporal-ensembler instance, if the model supports it.

        Only called when ``capabilities.supports_temporal_ensemble`` is true and
        the session is configured to use it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not provide a temporal ensembler"
        )
