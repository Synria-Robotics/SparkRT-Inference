"""Pi0.5 adapter - VLA with a flow-matching denoising loop.

Pi0.5 is the latency-critical, *stateful-per-chunk* shape:

    prepare images + language  ->  embed prefix (SigLIP + PaliGemma)  ->  KV cache
                                    -> denoise loop (N steps over a 300M expert)
                                    -> action chunk

The adapter declares regions that mirror exactly what
``PI05Pytorch.sample_actions`` does, but split at the natural seams:

* ``encode_prefix`` (run once per chunk, **not** capturable): embeds the images
  and language prompt and runs the PaliGemma prefill to build the KV cache. This
  involves HF control flow / variable content and is not the hot path.
* ``embed_suffix`` (run ``num_inference_steps`` times, **not** capturable):
  embeds the noisy actions + timestep into the suffix tokens. It is cheap (a few
  small projections) but builds its attention-mask constant via
  ``torch.tensor([...], device=cuda)`` - a host->device copy that is illegal
  during graph capture - so it stays eager.
* ``denoise_step`` (run ``num_inference_steps`` times, **capturable**): the
  expensive expert-transformer forward over the fixed-shape suffix against the
  cached prefix, plus the action projection. This is the latency-critical inner
  hot path and the CUDA-graph capture target. It mirrors the body of
  ``PI05Pytorch.denoise_step`` *after* ``embed_suffix`` and reuses every
  ``nn.Module`` (the expert, ``action_out_proj``); only the mask-assembly glue
  is inlined, exactly as ``encode_prefix`` mirrors the prefill glue.

The KV cache is passed to ``denoise_step`` as a *flat tuple of tensors* (so the
graph backend can allocate one static buffer per tensor and replay across
chunks); the per-layer ``sliding_window`` metadata - constant for the model - is
held on the adapter and used to rebuild the ``DynamicCache`` inside the region.
The denoise loop body (``x_t += dt * v_t``) stays in Python in ``predict_chunk``,
identical to ``sample_actions``, which keeps numerical parity exact.

Image/language preprocessing intentionally stays *outside* the regions (it has
data-dependent shapes and control flow), so the captured hot path is a pure
tensor-in/tensor-out graph a native core could reimplement 1:1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from sparkrt.adapters._pi05_kv_cache import ReadOnlyPrefixCache
from sparkrt.config.runtime import Pi05RuntimeConfig
from sparkrt.core.adapter import Capabilities, ModelAdapter
from sparkrt.core.region import Region


@dataclass
class _Pi05Context:
    schedules: dict[tuple[str, int, int, str], tuple[list[Any], list[float]]] = field(
        default_factory=dict
    )
    suffix_masks: dict[tuple[str, int, int, str], tuple[Any, Any]] = field(
        default_factory=dict
    )


class Pi05Adapter(ModelAdapter):
    """Adapter for ``PI05Pytorch`` via a SparkMind2 ``Pi05Agent``.

    :param agent: A constructed SparkMind2 ``Pi05Agent`` (provides ``.model``,
        ``.cfg`` and the ``prepare_images`` / ``_get_language_inputs`` helpers
        used to build model inputs).
    """

    def __init__(self, agent: Any, config: Optional[Pi05RuntimeConfig] = None) -> None:
        super().__init__()
        self._agent = agent
        self._model = agent._core_model()
        cfg = agent.cfg
        model_cfg = cfg.Model
        self._action_dim = int(model_cfg.output_features["action"].shape[0])
        self._chunk_size = int(model_cfg.chunk_size)
        self._max_action_dim = int(getattr(model_cfg, "max_action_dim", self._action_dim))

        # Camera keys (full ``observation.images.*`` keys, in order) and robot
        # state dim, surfaced through Capabilities for the SDK observation layer.
        input_features = model_cfg.input_features or {}
        self._image_keys = list(getattr(agent, "image_features", []) or [])
        from lerobot.utils.constants import OBS_STATE

        state_feat = input_features.get(OBS_STATE)
        self._state_dim = int(state_feat.shape[0]) if state_feat is not None else 0

        # Resolve runtime config: explicit > env vars > defaults.
        self._rtcfg = config if config is not None else Pi05RuntimeConfig.from_env()

        # Resolve num_steps: config value wins; None means read from checkpoint.
        if self._rtcfg.num_steps is not None:
            self._num_steps = self._rtcfg.num_steps
        else:
            self._num_steps = int(getattr(model_cfg, "num_inference_steps", 10))

        # Per-layer KV-cache sliding-window metadata (constant for the model);
        # learned lazily from the first prefix so denoise_step can rebuild the
        # DynamicCache from a flat tensor tuple.
        self._sliding_windows: Optional[List[Any]] = None
        self._caps = Capabilities(
            requires_prompt=True,
            is_iterative=True,
            num_inference_steps=self._num_steps,
            chunk_size=self._chunk_size,
            n_action_steps=int(model_cfg.n_action_steps),
            action_dim=self._action_dim,
            supports_temporal_ensemble=False,
            camera_keys=tuple(self._image_keys),
            state_dim=self._state_dim,
        )

    @property
    def capabilities(self) -> Capabilities:
        return self._caps

    def new_context(self) -> _Pi05Context:
        return _Pi05Context()

    def _get_schedule(
        self,
        ctx: _Pi05Context,
        device: Any,
        batch_size: int,
    ) -> tuple[list[Any], list[float]]:
        import torch

        schedule = self._rtcfg.schedule
        key = (str(device), int(batch_size), self._num_steps, schedule)
        cached = ctx.schedules.get(key)
        if cached is not None:
            return cached

        if schedule == "uniform":
            power = 1.0
        elif schedule == "power1.5":
            power = 1.5
        else:
            power = 2.0

        t_nodes = [
            ((self._num_steps - idx) / self._num_steps) ** power
            for idx in range(self._num_steps + 1)
        ]
        timesteps = [
            torch.tensor(t_nodes[idx], dtype=torch.float32, device=device).expand(batch_size)
            for idx in range(self._num_steps)
        ]
        dts = [t_nodes[idx + 1] - t_nodes[idx] for idx in range(self._num_steps)]
        cached = (timesteps, dts)
        ctx.schedules[key] = cached
        return cached


    def _get_suffix_masks(
        self,
        ctx: _Pi05Context,
        device: Any,
        batch_size: int,
        dtype: Any,
    ) -> tuple[Any, Any]:
        import torch

        key = (str(device), int(batch_size), self._chunk_size, str(dtype))
        cached = ctx.suffix_masks.get(key)
        if cached is not None:
            return cached

        suffix_pad_masks = torch.ones(
            batch_size,
            self._chunk_size,
            dtype=torch.bool,
            device=device,
        )
        suffix_att_mask_1d = torch.zeros(self._chunk_size, dtype=dtype, device=device)
        suffix_att_mask_1d[0] = 1
        suffix_att_masks = suffix_att_mask_1d[None, :].expand(batch_size, self._chunk_size)
        cached = (suffix_pad_masks, suffix_att_masks)
        ctx.suffix_masks[key] = cached
        return cached

    def build_regions(self) -> Dict[str, Region]:
        import torch
        import torch.nn.functional as F

        from sparkmind.learning.VLA.models.pi05_model import (
            clone_past_key_values,
            create_sinusoidal_pos_embedding,
            make_att_2d_masks,
        )

        model = self._model
        chunk_size = self._chunk_size
        attn_impl = self._rtcfg.attn_impl
        use_readonly_prefix_cache = self._resolve_readonly_prefix_cache()

        def encode_prefix(images, img_masks, tokens, masks):
            # Mirrors the prefix section of PI05Pytorch.sample_actions exactly.
            prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
                images, img_masks, tokens, masks
            )
            prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = prefix_pad_masks.cumsum(dim=1) - 1
            prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)
            language_model = model.paligemma_with_expert.paligemma.model.language_model
            language_model.config._attn_implementation = attn_impl  # noqa: SLF001
            if attn_impl == "sdpa":
                # HF's SDPA path uses the 4D mask as an additive bias and
                # requires it to match the query dtype (bf16); the eager path
                # tolerated the float32 mask. Cast to the attention weight dtype.
                prefix_att_2d_masks_4d = prefix_att_2d_masks_4d.to(
                    language_model.layers[0].self_attn.q_proj.weight.dtype
                )
            _, past_key_values = model.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d,
                position_ids=prefix_position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )
            return prefix_pad_masks, past_key_values

        def embed_suffix(x_t, timestep):
            # Mirrors PI05Pytorch.embed_suffix's numeric path, but leaves the
            # fixed suffix masks to the adapter context so they can be reused
            # across denoising steps and chunks.
            time_emb = create_sinusoidal_pos_embedding(
                timestep,
                model.action_in_proj.out_features,
                min_period=model.config.min_period,
                max_period=model.config.max_period,
                device=timestep.device,
            )
            time_emb = time_emb.type(dtype=timestep.dtype)
            action_emb = model.action_in_proj(x_t)
            time_emb = model.time_mlp_in(time_emb)
            time_emb = F.silu(time_emb)
            time_emb = model.time_mlp_out(time_emb)
            adarms_cond = F.silu(time_emb)
            return action_emb, adarms_cond

        def denoise_step(
            suffix_embs,
            adarms_cond,
            prefix_pad_masks,
            suffix_pad_masks,
            suffix_att_masks,
            *kv_tensors,
        ):
            # Mirrors PI05Pytorch.denoise_step *after* embed_suffix: assemble the
            # full attention mask + position ids, run the expert against the
            # (cloned) cached prefix, and project to a velocity. All ops are
            # device-side and fixed-shape, so this body is graph-capturable.
            #
            # Signature ordering matters for the graph backend: the two inputs
            # that change every denoising step (``suffix_embs``, ``adarms_cond``)
            # come first; everything after them - the prefix/suffix masks and the
            # KV cache - is constant across the loop, so ``invariant_from=2`` lets
            # the backend skip re-copying the (large) KV tensors on each replay.
            sliding = self._sliding_windows or []
            layers = tuple(
                (kv_tensors[2 * i], kv_tensors[2 * i + 1], sliding[i])
                for i in range(len(sliding))
            )
            can_use_readonly_prefix_cache = use_readonly_prefix_cache and all(
                sliding_window is None for sliding_window in sliding
            )
            if can_use_readonly_prefix_cache:
                past_key_values = ReadOnlyPrefixCache(layers)
            else:
                past_key_values = clone_past_key_values(layers)

            suffix_len = suffix_pad_masks.shape[1]
            batch_size = prefix_pad_masks.shape[0]
            prefix_len = prefix_pad_masks.shape[1]
            prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
                batch_size, suffix_len, prefix_len
            )
            suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
            full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
            prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
            position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
            full_att_2d_masks_4d = model._prepare_attention_masks_4d(full_att_2d_masks)
            gemma_expert = model.paligemma_with_expert.gemma_expert.model
            gemma_expert.config._attn_implementation = attn_impl  # noqa: SLF001
            if attn_impl == "sdpa":
                full_att_2d_masks_4d = full_att_2d_masks_4d.to(
                    gemma_expert.layers[0].self_attn.q_proj.weight.dtype
                )
            outputs_embeds, _ = model.paligemma_with_expert.forward(
                attention_mask=full_att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=[None, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            suffix_out = outputs_embeds[1][:, -chunk_size:].to(dtype=torch.float32)
            return model.action_out_proj(suffix_out)

        return {
            # Prefill: HF control flow + variable content -> eager only.
            "encode_prefix": Region("encode_prefix", encode_prefix, capturable=False),
            # Suffix embedding: cheap eager region; fixed suffix masks are
            # cached separately in the adapter context.
            "embed_suffix": Region("embed_suffix", embed_suffix, capturable=False),
            # Expert forward + projection: fixed-shape hot path -> captured.
            # Inputs 2.. (masks + KV cache) are loop-invariant within a chunk.
            "denoise_step": Region(
                "denoise_step", denoise_step, capturable=True, invariant_from=2
            ),
        }

    def _resolve_readonly_prefix_cache(self) -> bool:
        mode = self._rtcfg.readonly_prefix_cache.lower()
        if mode in {"1", "true", "yes", "on"}:
            return True
        if mode in {"0", "false", "no", "off"}:
            return False
        # auto: use read-only cache for cudagraph (where it was validated),
        # but not for torchcompile (adds numeric drift when combined).
        backend_name = getattr(self._backend, "name", "")
        return backend_name == "cudagraph"

    def predict_chunk(self, ctx: Any, batch: Dict[str, Any], *, noise: Any = None):
        model = self._model
        # Build model inputs using the agent's own (parity-exact) helpers; this
        # is preprocessing and stays outside the region bodies.
        images, img_masks = self._agent.prepare_images(batch)
        batch_size = images[0].shape[0]
        device = images[0].device
        tokens, masks = self._agent._get_language_inputs(batch, batch_size, device)

        # Sample noise *before* the prefill, exactly as sample_actions does, so
        # seeded parity matches bit-for-bit (the prefill consumes no RNG).
        if noise is None:
            actions_shape = (batch_size, self._chunk_size, self._max_action_dim)
            noise = model.sample_noise(actions_shape, device)

        prefix_pad_masks, past_key_values = self.region("encode_prefix")(
            images, img_masks, tokens, masks
        )

        # Flatten the KV cache into positional tensors for the capturable region;
        # record the (constant) per-layer sliding windows on first use.
        kv_tensors: List[Any] = []
        sliding_windows: List[Any] = []
        for keys, values, sliding_window in past_key_values:
            kv_tensors.append(keys)
            kv_tensors.append(values)
            sliding_windows.append(sliding_window)
        self._sliding_windows = sliding_windows

        if not isinstance(ctx, _Pi05Context):
            ctx = self.new_context()

        embed_suffix = self.region("embed_suffix")
        denoise = self.region("denoise_step")
        x_t = noise
        timesteps, dts = self._get_schedule(ctx, device, batch_size)
        for timestep, dt in zip(timesteps, dts):
            suffix_embs, adarms_cond = embed_suffix(x_t, timestep)
            suffix_pad_masks, suffix_att_masks = self._get_suffix_masks(
                ctx,
                device,
                batch_size,
                suffix_embs.dtype,
            )
            v_t = denoise(
                suffix_embs,
                adarms_cond,
                prefix_pad_masks,
                suffix_pad_masks,
                suffix_att_masks,
                *kv_tensors,
            )
            x_t = x_t + dt * v_t

        return x_t[:, :, : self._action_dim]
