"""CUDA-graph backend: capture a region once, replay it for low-latency steps.

This is the first *real* execution accelerator and the proof that the
``ExecutionBackend`` seam pays off: turning on graph capture is a backend swap,
with **zero** changes to adapters or the session.

Design (mirrors FlashRT's ``set_prompt`` / ``infer`` two-phase pattern):

* A ``capturable`` region is wrapped in a :class:`_CapturedRegion`. On its first
  call it allocates *static* input buffers (one per tensor argument), warms the
  region up on a side stream (to settle cuDNN/cuBLAS algorithm selection and any
  lazy allocation), then records the region into a :class:`torch.cuda.CUDAGraph`
  over those static buffers. Every later call copies the new inputs into the
  static buffers and ``replay()`` s the graph - a single CPU launch for the
  whole region.
* The captured graph operates on memory *addresses*, not values, so the same
  graph serves every chunk: the adapter copies a new KV cache / ``x_t`` /
  timestep into the static buffers and replays. Capture happens **once**.
* Anything not safe to capture (variable shapes, host-device syncs inside HF
  PaliGemma's prefill, tokenization) stays a non-capturable region and runs
  eagerly. Only the fixed-shape hot path (Pi0.5 ``denoise_step``) is captured.

Robustness: graph capture of a large HF forward can fail (a stray ``.item()``
or data-dependent branch raises during capture). Capture is therefore wrapped
in a guard that, on any failure, disables capture for that region and falls
back to eager execution with a one-time warning - correctness is never traded
for speed.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, List, Optional, Tuple

from sparkrt.backends.eager import EagerBackend
from sparkrt.core.region import Region


class _CapturedRegion:
    """Lazily capture a fixed-shape, tensor-in/tensor-out region into a graph.

    :param fn: The region body. Must take positional CUDA tensors and return a
        tensor (or a flat tuple/list of tensors).
    :param name: Region name, for diagnostics.
    :param warmup_steps: Side-stream warmup iterations before capture.
    :param invariant_from: Index from which positional inputs are loop-invariant
        (see :class:`~sparkrt.core.region.Region`); ``None`` if all inputs may
        change every call.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        name: str,
        warmup_steps: int = 3,
        invariant_from: Optional[int] = None,
    ) -> None:
        self._fn = fn
        self._name = name
        self._warmup = warmup_steps
        self._invariant_from = invariant_from
        self._graph: Any = None
        self._static_in: Optional[List[Any]] = None
        self._static_out: Optional[List[Any]] = None
        self._out_is_tuple = False
        self._in_shapes: Optional[Tuple[Tuple[int, ...], ...]] = None
        # For each loop-invariant input index, a reference to the last tensor
        # copied into the static buffer. Keeping the reference alive is what
        # makes the ``data_ptr`` comparison sound: the tensor's storage cannot
        # be freed and re-handed to a *different* input by the caching
        # allocator while we still hold it, so an equal pointer reliably means
        # "same data" (skip copy) and a differing pointer means "new data".
        self._held_invariant: dict[int, Any] = {}
        self._disabled = False
        self._warned_shape = False

    def _is_invariant(self, idx: int) -> bool:
        return self._invariant_from is not None and idx >= self._invariant_from

    def __call__(self, *args: Any) -> Any:
        import torch

        if self._disabled:
            return self._fn(*args)

        # Capture only works for an all-CUDA-tensor signature.
        if not all(isinstance(a, torch.Tensor) and a.is_cuda for a in args):
            self._disable("region inputs are not all CUDA tensors")
            return self._fn(*args)

        if self._graph is None:
            try:
                self._capture(args)
            except Exception as exc:  # noqa: BLE001 - any capture failure -> eager
                self._disable(f"graph capture failed ({type(exc).__name__}: {exc})")
                return self._fn(*args)

        shapes = tuple(tuple(a.shape) for a in args)
        if shapes != self._in_shapes:
            # A different shape can't reuse this graph; run eagerly (without
            # disabling - other calls may still match the captured shape).
            if not self._warned_shape:
                warnings.warn(
                    f"CudaGraphBackend[{self._name}]: input shape {shapes} differs "
                    f"from captured {self._in_shapes}; running this call eagerly.",
                    stacklevel=2,
                )
                self._warned_shape = True
            return self._fn(*args)

        assert self._static_in is not None
        for idx, (buf, arg) in enumerate(zip(self._static_in, args)):
            if self._is_invariant(idx):
                held = self._held_invariant.get(idx)
                # Skip the copy when this loop-invariant input still points at
                # the same storage we last copied (e.g. a KV cache reused for
                # every denoising step). Refresh when it changes (new chunk).
                if held is not None and held.data_ptr() == arg.data_ptr():
                    continue
                buf.copy_(arg)
                self._held_invariant[idx] = arg
            else:
                buf.copy_(arg)
        self._graph.replay()
        return self._clone_out()

    def _capture(self, args: Tuple[Any, ...]) -> None:
        import torch

        self._in_shapes = tuple(tuple(a.shape) for a in args)
        # Static input buffers we will copy real inputs into before each replay.
        self._static_in = [a.clone() for a in args]
        # Seed the invariant-tracking refs so the first replay can skip re-copying
        # inputs already captured into the static buffers.
        self._held_invariant = {
            idx: arg for idx, arg in enumerate(args) if self._is_invariant(idx)
        }

        # Warm up on a side stream so capture records steady-state kernels only.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(max(1, self._warmup)):
                self._fn(*self._static_in)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self._fn(*self._static_in)
        self._graph = graph

        if isinstance(out, (tuple, list)):
            self._out_is_tuple = True
            self._static_out = list(out)
        else:
            self._out_is_tuple = False
            self._static_out = [out]

    def _clone_out(self) -> Any:
        assert self._static_out is not None
        # Clone so the caller can hold the result across the next replay, which
        # overwrites the graph's output buffers in place.
        outs = [o.clone() for o in self._static_out]
        return tuple(outs) if self._out_is_tuple else outs[0]

    def _disable(self, reason: str) -> None:
        if not self._disabled:
            warnings.warn(
                f"CudaGraphBackend[{self._name}]: {reason}; "
                f"falling back to eager execution for this region.",
                stacklevel=3,
            )
        self._disabled = True
        self._graph = None
        self._static_in = None
        self._static_out = None
        self._held_invariant = {}


class CudaGraphBackend(EagerBackend):
    """Capture ``capturable`` regions into CUDA graphs; eager for the rest.

    :param device: Optional torch device string (used by ``synchronize``).
    :param warmup_steps: Side-stream warmup iterations before each capture.
    """

    name = "cudagraph"

    def __init__(self, device: Optional[str] = None, *, warmup_steps: int = 3) -> None:
        super().__init__(device=device)
        self._warmup_steps = warmup_steps
        self._warned_no_cuda = False

    def compile(self, region: Region) -> Callable[..., Any]:
        if not region.capturable:
            # Variable-shape / control-flow regions: run eagerly.
            return region.fn

        try:
            import torch
        except ImportError:
            return region.fn

        if not torch.cuda.is_available():
            if not self._warned_no_cuda:
                warnings.warn(
                    "CudaGraphBackend: CUDA is unavailable; capturable regions "
                    "run eagerly.",
                    stacklevel=2,
                )
                self._warned_no_cuda = True
            return region.fn

        return _CapturedRegion(
            region.fn,
            region.name,
            warmup_steps=self._warmup_steps,
            invariant_from=region.invariant_from,
        )
