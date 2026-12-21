"""torch.compile backend: inductor fusion for *every* region, capture on top.

This backend compiles every region, including Pi0.5 prefix encoding.
Regions with data-dependent control flow can benefit from compilation
even when CUDA graph capture is unavailable.

Composition:

* Every region body is wrapped in ``torch.compile`` (no-cudagraphs mode, so it
  does pure fusion and leaves graph capture to us).
* ``capturable`` regions are then wrapped in the same :class:`_CapturedRegion`
  the CUDA-graph backend uses, so we keep both the inductor fusion *and* the
  single-launch replay (plus the loop-invariant KV-copy skip). The compiled
  artifact is built during the capture warmup, so the recorded graph contains
  only steady-state fused kernels.
* Non-capturable regions return the compiled callable directly.

Robustness mirrors the CUDA-graph backend: if anything about a region defeats
capture it falls back to the (still compiled) eager callable; if compilation is
unavailable the region runs eagerly.
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Callable, Optional

from sparkrt.backends.cudagraph import CudaGraphBackend, _CapturedRegion
from sparkrt.core.region import Region


class TorchCompileBackend(CudaGraphBackend):
    """Compile every region with inductor; CUDA-graph the capturable ones.

    :param device: Optional torch device string (used by ``synchronize``).
    :param warmup_steps: Side-stream warmup iterations before each capture.
    :param mode: ``torch.compile`` mode. Defaults to
        ``"max-autotune-no-cudagraphs"`` (autotuned GEMMs/fusion, graph capture
        left to :class:`_CapturedRegion`). Override with ``SPARKRT_COMPILE_MODE``.
    :param capture: When ``True`` (default) capturable regions are additionally
        CUDA-graph captured on top of compilation; when ``False`` they run as the
        compiled callable only (useful to isolate the fusion contribution).
    """

    name = "torchcompile"

    def __init__(
        self,
        device: Optional[str] = None,
        *,
        warmup_steps: int = 3,
        mode: Optional[str] = None,
        capture: bool = True,
    ) -> None:
        super().__init__(device=device, warmup_steps=warmup_steps)
        self._mode = mode or os.environ.get(
            "SPARKRT_COMPILE_MODE", "max-autotune-no-cudagraphs"
        )
        self._capture = capture
        self._warned_no_compile = False

    def compile(self, region: Region) -> Callable[..., Any]:
        try:
            import torch
        except ImportError:
            return region.fn

        if not hasattr(torch, "compile"):
            if not self._warned_no_compile:
                warnings.warn(
                    "TorchCompileBackend: torch.compile is unavailable; "
                    "regions run eagerly.",
                    stacklevel=2,
                )
                self._warned_no_compile = True
            return region.fn

        compiled_fn = torch.compile(region.fn, mode=self._mode)

        if not (region.capturable and self._capture):
            # Non-capturable (e.g. the prefill) still benefits from fusion.
            return compiled_fn

        if not torch.cuda.is_available():
            if not self._warned_no_cuda:
                warnings.warn(
                    "TorchCompileBackend: CUDA is unavailable; compiled "
                    "capturable regions run without graph capture.",
                    stacklevel=2,
                )
                self._warned_no_cuda = True
            return compiled_fn

        # Reuse the proven manual-capture wrapper (single-launch replay +
        # loop-invariant KV-copy skip) over the *compiled* region body.
        return _CapturedRegion(
            compiled_fn,
            region.name,
            warmup_steps=self._warmup_steps,
            invariant_from=region.invariant_from,
        )
