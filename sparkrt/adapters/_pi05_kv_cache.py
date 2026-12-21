"""Read-only prefix KV-cache shim for Pi0.5 denoise_step.

``_ReadOnlyPrefixCache`` is a lightweight HF-cache-protocol adapter that wraps
the frozen prefix KV tensors (computed once by ``encode_prefix``) and avoids
cloning them on every denoising step.  It implements the minimal subset of the
HF ``DynamicCache`` interface used by ``PaliGemmaWithExpertModel.forward`` when
``use_cache=False``, i.e. cross-attending to a prefix without updating it.

When the backend is ``cudagraph`` and no sliding-window layers are present the
regular ``clone_past_key_values`` copy is replaced by this object.

For ``torchcompile`` the shim is disabled by default because it introduces a
small extra numeric drift when combined with Inductor fusion; the ``off`` or
``auto`` mode in :class:`~sparkrt.config.Pi05RuntimeConfig` controls this.
"""

from __future__ import annotations

from typing import Any


__all__ = ["ReadOnlyPrefixCache", "ReadOnlyPrefixCacheLayer"]


class ReadOnlyPrefixCacheLayer:
    """Minimal HF cache-layer shim for a single frozen prefix KV pair."""

    is_sliding = False
    is_compileable = False
    is_initialized = True

    def __init__(self, keys: Any, values: Any) -> None:
        self.keys = keys
        self.values = values

    def update(
        self, key_states: Any, value_states: Any, *args: Any, **kwargs: Any
    ) -> tuple[Any, Any]:
        import torch

        return (
            torch.cat([self.keys, key_states], dim=-2),
            torch.cat([self.values, value_states], dim=-2),
        )

    def get_seq_length(self) -> int:
        return int(self.keys.shape[-2])

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + int(query_length), 0

    def get_max_cache_shape(self) -> int:
        return -1


class ReadOnlyPrefixCache:
    """Cache-like prefix view that avoids cloning immutable prefix KV tensors.

    Implements the minimal subset of the HF DynamicCache protocol needed by
    ``PaliGemmaWithExpertModel.forward`` when ``use_cache=False``.

    :param layers: Tuple of ``(keys, values, sliding_window)`` triples as
        returned by ``encode_prefix``; ``sliding_window`` is used only to
        decide whether this optimisation is safe (requires all ``None``).
    """

    offloading = False
    is_compileable = False
    is_initialized = True

    def __init__(self, layers: tuple[tuple[Any, Any, Any], ...]) -> None:
        self.layers = [
            ReadOnlyPrefixCacheLayer(keys, values) for keys, values, _ in layers
        ]

    def update(
        self,
        key_states: Any,
        value_states: Any,
        layer_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        return self.layers[layer_idx].update(key_states, value_states, *args, **kwargs)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        if layer_idx >= len(self.layers):
            return int(query_length), 0
        return self.layers[layer_idx].get_mask_sizes(query_length)

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return -1
        return self.layers[layer_idx].get_max_cache_shape()

    @property
    def is_sliding(self) -> list[bool]:
        return [False for _ in self.layers]

    def __len__(self) -> int:
        return len(self.layers)
