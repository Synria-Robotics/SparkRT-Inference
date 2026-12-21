"""Execution backends and a small factory.

Three execution strategies sit behind one :class:`ExecutionBackend` seam, so
selecting a backend never changes adapter or session code:

* :class:`EagerBackend` - plain PyTorch, the correctness reference.
* :class:`CudaGraphBackend` - captures ``capturable`` regions into CUDA graphs
  (single-launch replay + loop-invariant input-copy skip); eager for the rest.
* :class:`TorchCompileBackend` - inductor fusion for *every* region (including
  the non-capturable prefill), with CUDA-graph capture layered on the capturable
  ones. The lever on dense-GEMM-bound, no-FP8 hardware.
"""

from __future__ import annotations

from typing import Optional

from sparkrt.core.backend import ExecutionBackend
from sparkrt.backends.eager import EagerBackend
from sparkrt.backends.cudagraph import CudaGraphBackend
from sparkrt.backends.torchcompile import TorchCompileBackend

__all__ = [
    "EagerBackend",
    "CudaGraphBackend",
    "TorchCompileBackend",
    "make_backend",
]


def make_backend(
    name: str,
    device: Optional[str] = None,
    *,
    warmup_steps: int = 3,
    compile_mode: Optional[str] = None,
) -> ExecutionBackend:
    """Construct a backend by name.

    :param name: ``"eager"``, ``"cudagraph"`` or ``"torchcompile"``.
    :param device: Torch device string (e.g. ``"cuda"``); backend-dependent.
    :param warmup_steps: Side-stream warmup iterations before CUDA graph capture.
    :param compile_mode: Optional ``torch.compile`` mode for TorchCompileBackend.
    :raises ValueError: On an unknown backend name.
    """
    name = name.lower()
    if name == "eager":
        return EagerBackend(device=device)
    if name == "cudagraph":
        return CudaGraphBackend(device=device, warmup_steps=warmup_steps)
    if name in ("torchcompile", "compile"):
        return TorchCompileBackend(
            device=device,
            warmup_steps=warmup_steps,
            mode=compile_mode,
        )
    raise ValueError(
        f"unknown backend {name!r}; expected one of: eager, cudagraph, torchcompile"
    )
