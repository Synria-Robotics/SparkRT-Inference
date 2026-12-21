"""ExecutionBackend: the seam between region declaration and execution.

Each backend turns a :class:`~sparkrt.core.region.Region` into a callable
for the adapter. EagerBackend runs the function directly, CudaGraphBackend
captures eligible regions for replay, and TorchCompileBackend compiles
regions with ``torch.compile``.
"""

from __future__ import annotations

import abc
from typing import Any, Callable

from sparkrt.core.region import Region


class ExecutionBackend(abc.ABC):
    """Abstract execution strategy for regions.

    A backend is stateless with respect to *model* state (KV caches, action
    queues live in the adapter/session); it only owns *execution* concerns
    (graph capture, streams, device placement).
    """

    #: Short, stable backend identifier used in logs and ``load_policy``.
    name: str = "abstract"

    @abc.abstractmethod
    def compile(self, region: Region) -> Callable[..., Any]:
        """Return a callable with the same signature as ``region.fn``.

        For eager execution this is ``region.fn`` itself; for graph backends it
        is a wrapper that records on first call(s) and replays thereafter. The
        returned callable is what the adapter actually invokes.
        """

    def synchronize(self) -> None:
        """Block until all submitted work on this backend has completed.

        Default is a no-op; device backends override it. Used by benchmarks and
        parity checks to make timing/comparison deterministic.
        """
        return None
