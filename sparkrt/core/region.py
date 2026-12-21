"""The Region: the atomic unit of execution shared by adapters and backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Region:
    """A pure, fixed-signature tensor-in / tensor-out unit of computation.

    A region is the contract between an adapter (which declares regions) and a
    backend (which decides how to run them). The signature is deliberately
    shaped like a C-ABI ``execute(inputs...) -> outputs`` call:

    * Inputs and outputs are tensors (or flat, statically-structured
      collections of tensors). No Python-only side effects.
    * The callable must not allocate persistent Python state; any reusable
      buffers belong to the adapter's context, not the region body.

    These constraints are what make a region runnable eagerly today, capturable
    into a CUDA graph next, and re-implementable 1:1 by a native core later -
    all behind the same ``ExecutionBackend.compile`` seam.

    :param name: Stable identifier, unique within an adapter (e.g. ``"forward"``,
        ``"encode_prefix"``, ``"denoise_step"``).
    :param fn: The computation. Receives the region's inputs, returns its
        outputs.
    :param capturable: ``True`` if the region runs at fixed shapes/dtypes and is
        therefore safe for a graph-capturing backend to record and replay.
        Eager backends ignore this flag.
    :param invariant_from: Index of the first positional input that is *constant
        across consecutive calls within one binding* (e.g. a KV cache reused for
        every step of a denoising loop). All inputs at this index and beyond are
        treated as loop-invariant: a graph backend copies them into its static
        buffers only when their underlying storage changes, skipping the copy on
        the repeated replays that share them. ``None`` means every input may
        change on every call. Variant inputs must therefore precede invariant
        ones in the signature. Eager backends ignore this flag.
    """

    name: str
    fn: Callable[..., Any]
    capturable: bool = False
    invariant_from: int | None = None
