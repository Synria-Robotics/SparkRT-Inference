"""ACT adapter - single-shot Action Chunking Transformer.

ACT is the simple execution shape: one forward pass maps an observation to a
full action chunk ``[B, chunk_size, action_dim]``; there is no sampling loop and
no language prompt. This adapter declares a single ``"forward"`` region and
replicates exactly the image-list assembly that ``ACTAgent.predict_action_chunk``
does before calling the module.

At inference the ACT forward is a fixed-shape, purely device-side computation
(the VAE encoder is skipped in eval, so there is no host-side control flow or
RNG): a ResNet backbone per camera plus a transformer encoder/decoder. That
makes it an ideal single-graph capture target. The region therefore takes its
inputs as *positional CUDA tensors* (``state`` then one tensor per camera) -
the form a graph backend can record over static buffers - and reconstructs the
tiny ``{state, images}`` dict the module indexes internally. Capture only kicks
in for the simple ``state + images`` configuration; exotic feature sets
(environment-state or DoF features) keep the eager dict path.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

from sparkrt.config import ActRuntimeConfig
from sparkrt.core.adapter import Capabilities, ModelAdapter
from sparkrt.core.region import Region


class ACTAdapter(ModelAdapter):
    """Adapter for :class:`sparkmind...act_model.ACTModel` via an ``ACTAgent``.

    :param agent: A constructed SparkMind2 ``ACTAgent`` (provides ``.model``,
        ``.cfg`` and ``.image_features``).
    """

    def __init__(self, agent: Any, config: Optional[ActRuntimeConfig] = None) -> None:
        super().__init__()
        self._agent = agent
        self._model = agent.model
        cfg = agent.cfg
        self._rtcfg = config if config is not None else ActRuntimeConfig.from_env()
        # image_features is a dict {obs_key: feature}; we only need the keys,
        # in order, to assemble the OBS_IMAGES list the module expects.
        self._image_keys = list(getattr(agent, "image_features", {}) or {})

        model = self._model
        model_cfg = cfg.Model
        self._use_cuda_amp = str(getattr(agent, "device", "")).startswith("cuda")
        self._has_state = getattr(model_cfg, "robot_state_feature", None) is not None
        has_env_state = getattr(model_cfg, "env_state_feature", None) is not None
        uses_dof = bool(getattr(model, "use_dof_features", False))
        # The positional/captured path covers the common ACT shape (robot state
        # + camera images). Anything that pulls extra batch keys into the module
        # forward stays on the eager dict path to preserve correctness.
        self._capturable = (
            bool(self._image_keys) and not has_env_state and not uses_dof
        )

        action_dim = int(model_cfg.output_features["action"].shape[0])
        state_dim = 0
        if self._has_state:
            state_feat = model_cfg.input_features.get(OBS_STATE)
            if state_feat is not None:
                state_dim = int(state_feat.shape[0])
        trainer_cfg = getattr(cfg, "Trainer", None)
        checkpoint_coeff = getattr(trainer_cfg, "temporal_ensemble_coeff", None)
        ensemble_coeff = (
            self._rtcfg.temporal_ensemble_coeff
            if self._rtcfg.temporal_ensemble_coeff is not None
            else checkpoint_coeff
        )
        if ensemble_coeff is not None:
            ensemble_coeff = float(ensemble_coeff)
        self._ensemble_coeff = ensemble_coeff
        self._caps = Capabilities(
            requires_prompt=False,
            is_iterative=False,
            num_inference_steps=1,
            chunk_size=int(model_cfg.chunk_size),
            n_action_steps=int(model_cfg.n_action_steps),
            action_dim=action_dim,
            supports_temporal_ensemble=ensemble_coeff is not None,
            camera_keys=tuple(self._image_keys),
            state_dim=state_dim,
        )

    @property
    def capabilities(self) -> Capabilities:
        return self._caps

    def build_regions(self) -> Dict[str, Region]:
        model = self._model
        use_cuda_amp = self._use_cuda_amp

        if not self._capturable:
            # Eager fallback: the module indexes whatever keys it needs straight
            # out of the full batch dict (env-state / DoF configurations).
            def forward_dict(batch: Dict[str, Any]):
                import torch

                with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda_amp):
                    return model(batch)[0]

            return {"forward": Region("forward", forward_dict, capturable=False)}

        has_state = self._has_state

        def forward(*tensors: Any):
            import torch

            # Positional layout: (state, img0, img1, ...) when a robot-state
            # feature is present, else (img0, img1, ...). Rebuild the minimal
            # dict the module forward indexes; ACTModel returns
            # (actions, (mu, log_sigma)) and we want the actions.
            if has_state:
                batch = {OBS_STATE: tensors[0], OBS_IMAGES: list(tensors[1:])}
            else:
                batch = {OBS_IMAGES: list(tensors)}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda_amp):
                return model(batch)[0]

        # Fixed-shape backbone + transformer over static buffers -> capturable.
        return {"forward": Region("forward", forward, capturable=True)}

    def predict_chunk(self, ctx: Any, batch: Dict[str, Any], *, noise: Any = None):
        if not self._capturable:
            # Assemble the multi-camera image list exactly as the agent does.
            batch = dict(batch)
            batch[OBS_IMAGES] = [batch[key] for key in self._image_keys]
            return self.region("forward")(batch)

        # Pass the exact tensors the module needs, positionally, so a graph
        # backend can capture/replay the region.
        images = [batch[key] for key in self._image_keys]
        args: List[Any] = [batch[OBS_STATE], *images] if self._has_state else images
        return self.region("forward")(*args)

    def make_ensembler(self) -> Any:
        from sparkmind.learning.IL.models.act_model import ACTTemporalEnsembler

        if self._ensemble_coeff is None:
            raise NotImplementedError("temporal ensemble not enabled for this model")
        return ACTTemporalEnsembler(self._ensemble_coeff, self._caps.chunk_size)
