"""Eager backend: run regions directly through PyTorch.

This is the reference execution path. It does no graph capture and makes no
assumptions about shapes, so it works for every region (capturable or not) and
serves as the correctness baseline that faster backends are checked against.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from sparkrt.core.backend import ExecutionBackend
from sparkrt.core.region import Region


class EagerBackend(ExecutionBackend):
    """Execute each region by calling its ``fn`` immediately.

    :param device: Optional torch device string used only by :meth:`synchronize`
        to pick the right device to wait on.
    """

    name = "eager"

    def __init__(self, device: Optional[str] = None) -> None:
        self._device = device

    def compile(self, region: Region) -> Callable[..., Any]:
        # Nothing to compile: the region body *is* the executable.
        return region.fn

    def synchronize(self) -> None:
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
