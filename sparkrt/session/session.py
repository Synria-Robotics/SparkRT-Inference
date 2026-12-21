"""InferenceSession: one stateful, model-agnostic ``select_action`` loop.

The session selects an action strategy from the adapter's :class:`Capabilities`.
The adapter handles model-specific work and the backend executes each region.

Two consumption strategies, chosen from capabilities:

* **Action queue** (default, used by both ACT and Pi0.5): predict a chunk, take
  ``n_action_steps`` actions from it, serve them one per call, re-query when
  empty. Mirrors SparkMind2's agent queues exactly.
* **Temporal ensemble** (ACT only, optional): predict a chunk every call and
  blend overlapping predictions via the adapter's ensembler.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, Optional

from sparkrt.core.adapter import ModelAdapter
from sparkrt.core.backend import ExecutionBackend
from sparkrt.processors.base import Processor


class InferenceSession:
    """Drives ``select_action`` over an adapter + processor + backend.

    :param adapter: Model adapter (already constructed around a model).
    :param processor: Obs/action processor for this model.
    :param backend: Execution backend; attached to the adapter here.
    :param use_temporal_ensemble: Force temporal ensembling on/off. ``None``
        (default) uses it iff the model supports it.
    """

    def __init__(
        self,
        adapter: ModelAdapter,
        processor: Processor,
        backend: ExecutionBackend,
        *,
        use_temporal_ensemble: Optional[bool] = None,
    ) -> None:
        self.adapter = adapter
        self.processor = processor
        self.backend = backend

        adapter.attach_backend(backend)
        self.caps = adapter.capabilities

        if use_temporal_ensemble is None:
            self._use_ensemble = self.caps.supports_temporal_ensemble
        else:
            if use_temporal_ensemble and not self.caps.supports_temporal_ensemble:
                raise ValueError("this model does not support temporal ensembling")
            self._use_ensemble = use_temporal_ensemble

        self._ctx = adapter.new_context()
        self._ensembler = adapter.make_ensembler() if self._use_ensemble else None
        self._queue: deque = deque(maxlen=self.caps.n_action_steps)

    # -- lifecycle --------------------------------------------------------

    def reset(self, task: Optional[str] = None) -> None:
        """Reset per-episode state. Call whenever the environment resets.

        :param task: Reserved for future cross-step prompt caching. The language
            prompt is currently carried in each observation, so this is a no-op
            beyond clearing buffers.
        """
        self._ctx = self.adapter.new_context()
        self._queue.clear()
        if self._ensembler is not None:
            self._ensembler.reset()

    # -- inference --------------------------------------------------------

    def select_action(self, obs: Dict[str, Any], *, noise: Any = None) -> Any:
        """Return a single environment-space action for ``obs``.

        :param obs: Policy-format observation dict (tensors; includes a ``task``
            string for prompted models). The caller owns env-specific glue.
        :param noise: Optional seeded noise for reproducible sampling (parity
            checks). Ignored by deterministic models.
        """
        import torch

        with torch.inference_mode():
            batch = self.processor.preprocess(obs)

            if self._ensembler is not None:
                chunk = self.adapter.predict_chunk(self._ctx, batch, noise=noise)
                action = self._ensembler.update(chunk)
            else:
                if len(self._queue) == 0:
                    chunk = self.adapter.predict_chunk(self._ctx, batch, noise=noise)
                    chunk = chunk[:, : self.caps.n_action_steps]
                    # Queue holds (n_action_steps, batch, action_dim) order.
                    self._queue.extend(chunk.transpose(0, 1))
                action = self._queue.popleft()

        return self.processor.postprocess(action)

    def predict_chunk(self, obs: Dict[str, Any], *, noise: Any = None) -> Any:
        """Predict a full action chunk without queue/ensemble bookkeeping.

        Useful for benchmarking and parity checks against SparkMind2's
        ``predict_action_chunk`` / ``sample_actions``. Returns the raw
        model-space chunk ``[B, chunk_size, action_dim]`` (no postprocessing).
        """
        import torch

        with torch.inference_mode():
            batch = self.processor.preprocess(obs)
            return self.adapter.predict_chunk(self._ctx, batch, noise=noise)
