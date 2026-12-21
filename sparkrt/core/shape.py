"""Shape keys and bucketing - kept minimal and bounded on purpose.

Bucketing rounds variable dimensions such as prompt length up to a small
set of fixed sizes. This limits the number of CUDA graphs needed for replay.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


def bucket_length(length: int, buckets: Tuple[int, ...]) -> int:
    """Snap ``length`` up to the smallest bucket that fits it.

    :param length: Actual (e.g. token) length.
    :param buckets: Ascending allowed lengths, e.g. ``(48, 100, 200)``.
    :return: The smallest bucket ``>= length``; the largest bucket if none fit
        (the caller is responsible for ensuring inputs never exceed it).
    """
    for b in buckets:
        if length <= b:
            return b
    return buckets[-1]


@dataclass(frozen=True)
class ShapeKey:
    """Identifies a fixed execution shape for graph capture/replay.

    Only dimensions that actually change the captured graph belong here, and
    each should already be bucketed/fixed by the adapter before constructing a
    key. Being a frozen dataclass, it is hashable and usable as a dict key.

    :param batch: Batch size (typically 1 on the edge).
    :param seq_len: Bucketed prompt/sequence length (0 for promptless models).
    :param num_views: Number of camera views.
    :param chunk_size: Action-chunk length.
    """

    batch: int
    seq_len: int
    num_views: int
    chunk_size: int
