"""Dataset-free checkpoint loader for SparkMind2 policy artifacts.

The training stack builds an agent by way of a Hydra config, a ``LeRobotDataset``
(for normalization stats *and* to derive model input/output features), an
``accelerate`` wrapper and an optimizer. None of that is needed for inference:
the checkpoint directory already contains everything required to reconstruct the
model and its pre/post processors:

    pretrained_model/
        config.json                                   # model config (cfg.Model)
        train_config.json                             # full Hydra cfg (Trainer/Agent)
        model.safetensors                             # weights
        policy_preprocessor.json  + *_normalizer_processor.safetensors
        policy_postprocessor.json + *_unnormalizer_processor.safetensors

:func:`load_policy_handle` reconstructs a :class:`PolicyHandle` that quacks like a
SparkMind2 agent (``.model``, ``.cfg``, ``.image_features``, ``.preprocessor``,
``.postprocessor`` plus the Pi0.5 ``prepare_images`` / ``_get_language_inputs``
helpers) so the existing adapters consume it unchanged. This keeps the runtime
free of the training framework at inference time while reusing SparkMind2's
*blessed* model classes and processor pipelines for exact numerical parity.
"""

from __future__ import annotations

import copy
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


PRETRAINED_SUBDIR_NAME = "pretrained_model"
PRETRAINED_CHECKPOINT_FILES = ("config.json", "model.safetensors")
ROBOT_IO_FILENAME = "robot_io.json"


def _canonical_model_type(value: str) -> str:
    key = str(value).strip().lower().replace("-", "_")
    aliases = {
        "pi0.5": "pi05",
        "pi0_5": "pi05",
        "pi_05": "pi05",
        "pi_0_5": "pi05",
    }
    return aliases.get(key, key)


def _has_pretrained_files(path: Path) -> bool:
    return path.is_dir() and all((path / name).is_file() for name in PRETRAINED_CHECKPOINT_FILES)


def resolve_pretrained_bundle_dir(checkpoint_dir: str | Path) -> Path:
    """Resolve a step checkpoint root or a direct ``pretrained_model`` path."""
    path = Path(checkpoint_dir).expanduser()
    if _has_pretrained_files(path):
        return path

    pretrained = path / PRETRAINED_SUBDIR_NAME
    if _has_pretrained_files(pretrained):
        return pretrained

    return path


def _validate_robot_io(payload: Any, *, source: Path) -> Mapping[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"{source} must contain a JSON object")

    arm_mode = payload.get("arm_mode")
    if arm_mode is not None and arm_mode not in {"single_arm", "dual_arm"}:
        raise ValueError(
            f"{source} has invalid arm_mode={arm_mode!r}; expected 'single_arm' or 'dual_arm'"
        )

    gripper_range = payload.get("gripper_range")
    if gripper_range is not None:
        if (
            not isinstance(gripper_range, list)
            or len(gripper_range) != 2
            or not all(isinstance(v, (int, float)) for v in gripper_range)
        ):
            raise ValueError(f"{source} gripper_range must be a two-number JSON array")

    return payload


def load_robot_io_from_checkpoint(checkpoint_dir: str | Path) -> Optional[Mapping[str, Any]]:
    """Load optional ``robot_io.json`` from a checkpoint bundle."""
    bundle = resolve_pretrained_bundle_dir(checkpoint_dir)
    path = bundle / ROBOT_IO_FILENAME
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return _validate_robot_io(json.load(fh), source=path)


class PolicyHandle:
    """Minimal, agent-shaped surface the runtime adapters depend on.

    A handle is intentionally duck-typed against the SparkMind2 agents so that
    :data:`sparkrt.adapters.ADAPTER_REGISTRY` entries work against either a real
    agent or a standalone-loaded checkpoint without branching.

    :param model: The reconstructed (and weight-loaded) policy ``nn.Module``.
    :param cfg: The ``train`` Hydra config (exposes ``.Model`` / ``.Trainer``).
    :param preprocessor: SparkMind2 observation pre-processing pipeline.
    :param postprocessor: SparkMind2 action post-processing pipeline.
    :param image_features: Visual feature description - a ``{key: feature}`` dict
        for ACT, an ordered ``[key, ...]`` list for Pi0.5 (matches each agent).
    :param device: Torch device string the model lives on.
    """

    def __init__(
        self,
        *,
        model: Any,
        cfg: Any,
        preprocessor: Any,
        postprocessor: Any,
        image_features: Any,
        device: str,
        checkpoint_dir: str,
        model_type: str,
        robot_io: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.image_features = image_features
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.model_type = model_type
        self.robot_io = copy.deepcopy(robot_io) if robot_io is not None else None

    def _core_model(self) -> Any:
        """:return: The underlying module, unwrapped from any DDP wrapper."""
        return self.model.module if hasattr(self.model, "module") else self.model


def _default_device(device: Optional[str]) -> str:
    if device is not None:
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _rebuild_features(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Reconstruct ``{key: ModelFeature}`` from serialized config features.

    ``config.json`` stores features as ``{"type": "VISUAL", "shape": [...]}``;
    the model classes test ``feature.type is FeatureType.VISUAL`` (identity), so
    the plain strings must be re-promoted to real ``FeatureType`` enum members.
    This mirrors what the trainer does from dataset metadata, but sourced from
    the checkpoint's own (authoritative) saved config instead of a dataset.

    :param raw: Mapping of feature key to ``{"type", "shape"}`` dicts.
    :return: Mapping of feature key to :class:`ModelFeature` objects.
    """
    try:
        from sparkmind.utils.type_utils import FeatureType, ModelFeature
    except ImportError:
        from lerobot.configs.types import FeatureType, PolicyFeature as ModelFeature

    return {
        key: ModelFeature(type=FeatureType(spec["type"]), shape=tuple(spec["shape"]))
        for key, spec in (raw or {}).items()
    }


def _build_cfg(checkpoint_dir: str) -> Any:
    """Assemble the ``train`` config with authoritative model features.

    :param checkpoint_dir: Checkpoint ``pretrained_model`` directory.
    :return: An OmegaConf ``train`` config (has ``.Model`` / ``.Trainer``).
    """
    from omegaconf import OmegaConf

    with open(os.path.join(checkpoint_dir, "train_config.json")) as fh:
        serialized_train = json.load(fh)
    if "train" in serialized_train:
        cfg = OmegaConf.create(serialized_train["train"])
    else:
        # Newer LeRobot/SparkMind checkpoints serialize a flat training config
        # with a top-level ``policy`` section.  Standalone inference only uses
        # ``cfg.Model``, which is replaced from authoritative config.json below.
        cfg = OmegaConf.create({})

    with open(os.path.join(checkpoint_dir, "config.json")) as fh:
        model_json = json.load(fh)

    # The checkpoint's config.json is the source of truth for the model config;
    # the train_config Model section may carry stale dataset-derived features.
    cfg.Model = OmegaConf.create(model_json)
    # Re-promote features to enum-typed ModelFeature objects (see _rebuild_features).
    cfg.Model.input_features = _rebuild_features(model_json.get("input_features", {}))
    cfg.Model.output_features = _rebuild_features(model_json.get("output_features", {}))
    input_features = cfg.Model.input_features
    output_features = cfg.Model.output_features
    cfg.Model.robot_state_feature = input_features.get("observation.state")
    cfg.Model.env_state_feature = next(
        (feature for feature in input_features.values() if feature.type.value == "ENV"),
        None,
    )
    cfg.Model.image_features = {
        key: feature
        for key, feature in input_features.items()
        if feature.type.value == "VISUAL"
    }
    cfg.Model.action_feature = output_features.get("action")
    return cfg


def _load_processors(checkpoint_dir: str, device: str) -> tuple[Any, Any]:
    """Load the saved pre/post processor pipelines from the artifact.

    :param checkpoint_dir: Checkpoint ``pretrained_model`` directory.
    :param device: Target device string for the pre-processor's device step.
    :return: ``(preprocessor, postprocessor)`` pipelines.
    """
    import torch
    from safetensors.torch import load_file

    root = Path(checkpoint_dir)
    pre_config = json.loads((root / "policy_preprocessor.json").read_text(encoding="utf-8"))
    post_config = json.loads((root / "policy_postprocessor.json").read_text(encoding="utf-8"))

    def normalization_step(config: Dict[str, Any], registry_name: str) -> Dict[str, Any]:
        for step in config.get("steps", []):
            if step.get("registry_name") == registry_name:
                return step
        raise ValueError(f"{config.get('name', 'processor')} is missing {registry_name}")

    pre_step = normalization_step(pre_config, "normalizer_processor")
    post_step = normalization_step(post_config, "unnormalizer_processor")
    pre_stats = load_file(str(root / pre_step["state_file"]), device="cpu")
    post_stats = load_file(str(root / post_step["state_file"]), device="cpu")

    def normalize(value: Any, key: str, mode: str, stats: Dict[str, Any]) -> Any:
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        inference_dtype = torch.float32
        tensor = tensor.to(device=device, dtype=inference_dtype)
        if mode == "MEAN_STD":
            return (tensor - stats[f"{key}.mean"].to(device=device, dtype=inference_dtype)) / (
                stats[f"{key}.std"].to(device=device, dtype=inference_dtype) + 1e-8
            )
        if mode == "MIN_MAX":
            low = stats[f"{key}.min"].to(device=device, dtype=inference_dtype)
            high = stats[f"{key}.max"].to(device=device, dtype=inference_dtype)
            denominator = torch.where(high == low, torch.full_like(high, 1e-8), high - low)
            return 2.0 * (tensor - low) / denominator - 1.0
        if mode in {"QUANTILES", "QUANTILE10"}:
            low_name, high_name = ("q01", "q99") if mode == "QUANTILES" else ("q10", "q90")
            low = stats[f"{key}.{low_name}"].to(device=device, dtype=inference_dtype)
            high = stats[f"{key}.{high_name}"].to(device=device, dtype=inference_dtype)
            denominator = torch.where(high == low, torch.full_like(high, 1e-8), high - low)
            return 2.0 * (tensor - low) / denominator - 1.0
        return tensor

    def denormalize(value: Any, key: str, mode: str, stats: Dict[str, Any]) -> Any:
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        if mode == "MEAN_STD":
            return tensor * stats[f"{key}.std"].to(tensor.device) + stats[f"{key}.mean"].to(
                tensor.device
            )
        if mode == "MIN_MAX":
            low = stats[f"{key}.min"].to(tensor.device)
            high = stats[f"{key}.max"].to(tensor.device)
            denominator = torch.where(high == low, torch.full_like(high, 1e-8), high - low)
            return (tensor + 1.0) * 0.5 * denominator + low
        if mode in {"QUANTILES", "QUANTILE10"}:
            low_name, high_name = ("q01", "q99") if mode == "QUANTILES" else ("q10", "q90")
            low = stats[f"{key}.{low_name}"].to(tensor.device)
            high = stats[f"{key}.{high_name}"].to(tensor.device)
            denominator = torch.where(high == low, torch.full_like(high, 1e-8), high - low)
            return (tensor + 1.0) * 0.5 * denominator + low
        return tensor

    pre_norm_map = pre_step["config"].get("norm_map", {})
    pre_features = pre_step["config"].get("features", {})
    post_norm_map = post_step["config"].get("norm_map", {})
    post_features = post_step["config"].get("features", {})

    def preprocessor(observation: Dict[str, Any]) -> Dict[str, Any]:
        batch: Dict[str, Any] = {}
        for key, value in observation.items():
            feature = pre_features.get(key)
            if feature is None:
                batch[key] = value
                continue
            normalized = normalize(value, key, pre_norm_map.get(feature["type"], "IDENTITY"), pre_stats)
            batch[key] = normalized.unsqueeze(0)
        return batch

    def postprocessor(action: Any) -> Any:
        feature = post_features["action"]
        return denormalize(
            action,
            "action",
            post_norm_map.get(feature["type"], "IDENTITY"),
            post_stats,
        )

    return preprocessor, postprocessor


def _load_act_model(cfg: Any, checkpoint_dir: str, device: str) -> Any:
    """Build an ACT model and load its weights.

    :param cfg: The ``train`` config (uses ``cfg.Model``).
    :param checkpoint_dir: Checkpoint ``pretrained_model`` directory.
    :param device: Target device string.
    :return: The weight-loaded, ``eval``-mode ACT model.
    """
    from sparkmind.learning.IL.models.act_model import ACTModel
    from safetensors.torch import load_file
    import torch

    if str(device).startswith("cuda"):
        # Jetson uses unified system/GPU memory. Initialize the CUDA context and
        # cuBLAS handle before the model occupies a large contiguous region;
        # lazy initialization after model transfer can fail with
        # CUBLAS_STATUS_ALLOC_FAILED even though the model itself fits.
        warmup = torch.ones((1, 1), device=device)
        torch.matmul(warmup, warmup)
        torch.cuda.synchronize()
        del warmup

    # The checkpoint contains the complete backbone state. Avoid an unnecessary
    # torchvision download during construction; strict loading below verifies
    # that every model parameter is supplied by the checkpoint.
    cfg.Model.pretrained_backbone_weights = None
    model = ACTModel(cfg.Model)
    weights_path = Path(checkpoint_dir) / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing ACT model weights: {weights_path}")
    state = load_file(str(weights_path), device="cpu")
    model_state = model.state_dict()
    if any(key.startswith("model.") for key in state) and not any(
        key.startswith("model.") for key in model_state
    ):
        state = {key.removeprefix("model."): value for key, value in state.items()}
    compatible = {
        key: value
        for key, value in state.items()
        if key in model_state and model_state[key].shape == value.shape
    }
    missing = [key for key in model_state if key not in compatible]
    if missing:
        raise RuntimeError(
            f"Checkpoint missing {len(missing)} ACT model key(s), e.g. {missing[:12]!r}"
        )
    model.load_state_dict(compatible, strict=False)
    model = model.to(device)
    model.eval()
    return model


_PI05_ALLOWED_STATS_PREFIXES = (
    "normalize_inputs.",
    "normalize_targets.",
    "unnormalize_outputs.",
    "model.normalize_inputs.",
    "model.normalize_targets.",
    "model.unnormalize_outputs.",
)
_PI05_UNUSED_LANGUAGE_HEAD_WEIGHTS = {
    "paligemma_with_expert.paligemma.lm_head.weight",
    "paligemma_with_expert.gemma_expert.lm_head.weight",
}
_PI05_TOKEN_EMBEDDING_WEIGHT = (
    "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
)
_PI05_LANGUAGE_MLP_PREFIX = "paligemma_with_expert.paligemma.model.language_model.layers."
_PI05_LANGUAGE_MLP_WEIGHTS = (
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)
_PI05_ALLOWED_STATS_SUFFIXES = (
    ".mean",
    ".std",
    ".min",
    ".max",
    ".q01",
    ".q10",
    ".q50",
    ".q90",
    ".q99",
)


def _is_pi05_auxiliary_weight(key: str) -> bool:
    """Return whether a checkpoint tensor is processor metadata, not a model weight."""
    return key.startswith(_PI05_ALLOWED_STATS_PREFIXES) and key.endswith(
        _PI05_ALLOWED_STATS_SUFFIXES
    )


def _pi05_weight_key_candidates(source_key: str) -> tuple[str, ...]:
    """Return supported SparkMind/LeRobot names for one Pi0.5 checkpoint tensor."""
    key = source_key.removeprefix("model.")
    if key.startswith("action_time_mlp_in."):
        key = key.replace("action_time_mlp_in.", "time_mlp_in.", 1)
    elif key.startswith("action_time_mlp_out."):
        key = key.replace("action_time_mlp_out.", "time_mlp_out.", 1)

    candidates = [key]
    vision_model_marker = ".vision_tower.vision_model."
    vision_marker = ".vision_tower."
    if vision_model_marker in key:
        candidates.append(key.replace(vision_model_marker, vision_marker, 1))
    elif vision_marker in key:
        candidates.append(key.replace(vision_marker, vision_model_marker, 1))
    return tuple(dict.fromkeys(candidates))


def _build_pi05_weight_map(
    source_keys: list[str],
    target_keys: set[str],
) -> dict[str, str]:
    """Map checkpoint tensor names to the installed SparkMind model layout strictly."""
    mapped: dict[str, str] = {}
    target_sources: dict[str, str] = {}
    unexpected: list[str] = []

    for source_key in source_keys:
        if _is_pi05_auxiliary_weight(source_key):
            continue
        target_key = next(
            (
                candidate
                for candidate in _pi05_weight_key_candidates(source_key)
                if candidate in target_keys
            ),
            None,
        )
        if target_key is None:
            unexpected.append(source_key)
            continue
        previous = target_sources.get(target_key)
        if previous is not None:
            raise RuntimeError(
                "Pi0.5 checkpoint maps multiple tensors to "
                f"{target_key!r}: {previous!r}, {source_key!r}"
            )
        mapped[source_key] = target_key
        target_sources[target_key] = source_key

    missing = sorted(target_keys - set(target_sources))
    if missing or unexpected:
        raise RuntimeError(
            "Pi0.5 weights do not match the installed model layout: "
            f"missing={len(missing)} unexpected={len(unexpected)} "
            f"missing_sample={missing[:8]!r} unexpected_sample={unexpected[:8]!r}"
        )
    return mapped


def _set_module_tensor(module: Any, tensor_name: str, value: Any) -> None:
    """Replace one meta parameter/buffer without materializing the rest of the model."""
    import torch

    path = tensor_name.split(".")
    owner = module
    for component in path[:-1]:
        owner = getattr(owner, component)
    leaf = path[-1]
    if leaf in owner._parameters:
        previous = owner._parameters[leaf]
        owner._parameters[leaf] = torch.nn.Parameter(
            value,
            requires_grad=bool(previous.requires_grad),
        )
        return
    if leaf in owner._buffers:
        owner._buffers[leaf] = value
        return
    raise RuntimeError(f"Pi0.5 target tensor is not a parameter or buffer: {tensor_name}")


def _materialize_pi05_runtime_buffers(model: Any, device: str) -> None:
    """Recreate non-persistent buffers that are absent from ``model.safetensors``."""
    import torch

    module_name = "sparkmind.learning.VLA.models.pi_utils.init_utils"
    try:
        init_utils = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name and not module_name.startswith(exc.name):
            raise
    else:
        materialize = getattr(init_utils, "materialize_pi_runtime_buffers", None)
        if callable(materialize):
            materialize(model, device)

    unresolved: list[str] = []
    for module_name, module in model.named_modules():
        meta_buffers = {
            name: value
            for name, value in module._buffers.items()
            if value is not None and getattr(value, "is_meta", False)
        }
        if not meta_buffers:
            continue

        if set(meta_buffers) == {"position_ids"} and hasattr(module, "num_positions"):
            module._buffers["position_ids"] = torch.arange(
                int(module.num_positions),
                device=device,
            ).expand((1, -1))
            continue

        rotary_names = {"inv_freq", "original_inv_freq"}
        if set(meta_buffers).issubset(rotary_names) and hasattr(module, "config"):
            replacement = type(module)(module.config, device=torch.device(device))
            for name in meta_buffers:
                module._buffers[name] = replacement._buffers[name]
            if hasattr(replacement, "attention_scaling"):
                module.attention_scaling = replacement.attention_scaling
            continue

        unresolved.extend(f"{module_name}.{name}" for name in meta_buffers)

    if unresolved:
        raise RuntimeError(
            "Unsupported Pi0.5 meta runtime buffers: " + ", ".join(unresolved[:12])
        )


def _stream_pi05_weights(
    model: Any,
    weights_path: Path,
    device: str,
    *,
    skip_language_heads: bool = False,
    cpu_token_embedding: bool = False,
    compact_cuda: bool = False,
) -> None:
    """Assign a safetensors checkpoint to a meta Pi0.5 model one tensor at a time."""
    from safetensors import safe_open

    target_state = model.state_dict()
    target_keys = set(target_state)
    with safe_open(str(weights_path), framework="pt", device="cpu") as tensors:
        source_keys = list(tensors.keys())
        if skip_language_heads:
            target_keys -= _PI05_UNUSED_LANGUAGE_HEAD_WEIGHTS
            source_keys = [
                key for key in source_keys
                if key.removeprefix("model.") not in _PI05_UNUSED_LANGUAGE_HEAD_WEIGHTS
            ]
        weight_map = _build_pi05_weight_map(source_keys, target_keys)

        shape_errors: list[str] = []
        for source_key, target_key in weight_map.items():
            source_shape = tuple(tensors.get_slice(source_key).get_shape())
            target_shape = tuple(target_state[target_key].shape)
            if source_shape != target_shape:
                shape_errors.append(
                    f"{source_key}->{target_key}: checkpoint={source_shape} model={target_shape}"
                )
        if shape_errors:
            raise RuntimeError(
                "Pi0.5 checkpoint tensor shapes do not match: " + "; ".join(shape_errors[:8])
            )

        for source_key, target_key in weight_map.items():
            if (
                compact_cuda
                and target_key.startswith(_PI05_LANGUAGE_MLP_PREFIX)
                and target_key.endswith(_PI05_LANGUAGE_MLP_WEIGHTS)
            ):
                from sparkrt.io._pi05_low_memory import Int8WeightLinear

                parent_name, layer_name, _ = target_key.rsplit(".", 2)
                parent = model.get_submodule(parent_name)
                linear = getattr(parent, layer_name)
                setattr(
                    parent, layer_name,
                    Int8WeightLinear(linear, tensors.get_tensor(source_key), device),
                )
                continue
            expected = target_state[target_key]
            target_device = (
                "cpu" if cpu_token_embedding and target_key == _PI05_TOKEN_EMBEDDING_WEIGHT
                else device
            )
            value = tensors.get_tensor(source_key).to(device=target_device, dtype=expected.dtype)
            _set_module_tensor(model, target_key, value)


def _offload_pi05_token_lookup(model: Any, device: str) -> None:
    """Keep the vocabulary table on the host and transfer only the prompt embeddings."""
    embedding = model.paligemma_with_expert.paligemma.model.language_model.get_input_embeddings()
    embedding.to("cpu")

    def lookup_on_cpu(_module, args):
        return (args[0].to("cpu"),)

    def return_to_cuda(_module, _args, output):
        return output.to(device)

    embedding.register_forward_pre_hook(lookup_on_cpu)
    embedding.register_forward_hook(return_to_cuda)


def _load_pi05_model(cfg: Any, checkpoint_dir: str, device: str) -> Any:
    """Build a Pi0.5 model (empty-init), load weights, materialize buffers.

    Pi0.5 is constructed on the meta device to skip the expensive PaliGemma /
    SigLIP random init, then the checkpoint weights are streamed in with the
    LeRobot key-fixing loader, and finally the non-persistent runtime buffers
    (rope ``inv_freq``, ``position_ids``, ``embed_scale``) - which are *not* in
    the safetensors - are recreated. This is exactly the trainer's load order.

    :param cfg: The ``train`` config (uses ``cfg.Model``).
    :param checkpoint_dir: Checkpoint ``pretrained_model`` directory.
    :param device: Target device string.
    :return: The weight-loaded, ``eval``-mode Pi0.5 model.
    """
    import torch
    from sparkmind.learning.VLA.models.pi05_model import PI05Pytorch

    is_cuda = str(device).startswith("cuda")
    skip_language_heads = sys.platform == "win32" and is_cuda
    properties = torch.cuda.get_device_properties(device) if skip_language_heads else None
    cpu_token_embedding = properties is not None and properties.total_memory <= 8 * 2**30
    compact_cuda = (
        properties is not None
        and 5500 * 2**20 <= properties.total_memory <= 8 * 2**30
        and properties.major >= 8
        and cfg.Model.dtype == "bfloat16"
        and os.environ.get("SPARKRT_PI05_COMPACT_CUDA", "1") != "0"
    )
    if is_cuda:
        warmup = torch.ones((1, 1), device=device)
        torch.matmul(warmup, warmup)
        torch.cuda.synchronize(device)
        del warmup

    weights_path = _resolve_pi05_model_safetensors(checkpoint_dir)
    with torch.device("meta"):
        model = PI05Pytorch(cfg.Model, rtc_processor=None)
        if compact_cuda:
            from sparkrt.io._pi05_low_memory import configure_bf16_vision

            configure_bf16_vision(model)
    _stream_pi05_weights(
        model,
        weights_path,
        device,
        skip_language_heads=skip_language_heads,
        cpu_token_embedding=cpu_token_embedding,
        compact_cuda=compact_cuda,
    )
    if skip_language_heads:
        # PI05 calls the underlying Gemma models for hidden states and the KV cache.
        # The vocabulary projections are only used for language generation.
        model.paligemma_with_expert.paligemma.lm_head = None
        model.paligemma_with_expert.gemma_expert.lm_head = None
    _materialize_pi05_runtime_buffers(model, device)
    if cpu_token_embedding:
        _offload_pi05_token_lookup(model, device)

    remaining_meta = [name for name, value in model.named_parameters() if value.is_meta]
    remaining_meta.extend(
        name for name, value in model.named_buffers() if getattr(value, "is_meta", False)
    )
    if remaining_meta:
        raise RuntimeError(
            "Pi0.5 model still contains meta tensors after loading: "
            + ", ".join(remaining_meta[:12])
        )
    model.eval()
    return model


def _attach_pi05_helpers(handle: PolicyHandle) -> None:
    """Bind the Pi0.5 agent's input-building helpers onto the handle.

    ``prepare_images`` / ``_get_language_inputs`` only reference ``self.model``,
    ``self.cfg``, ``self.image_features``, ``self._tokenizer_name`` and
    ``self._cached_empty_prompt``; binding the unbound methods avoids
    duplicating (and drifting from) that parity-critical preprocessing.

    :param handle: The Pi0.5 :class:`PolicyHandle` to augment in place.
    """
    import numpy as np
    from transformers import AutoTokenizer

    from lerobot.utils.constants import OBS_STATE
    pi05_agent_class = _sparkmind_pi05_agent_class()

    handle._tokenizer_name = getattr(
        handle.cfg.Model, "tokenizer_name", "google/paligemma-3b-pt-224"
    )
    checkpoint_dir = Path(handle.checkpoint_dir)
    bundled_tokenizer = checkpoint_dir / "tokenizer"
    sibling_tokenizer = checkpoint_dir.parent / "tokenizer"
    tokenizer_ref = handle._tokenizer_name
    for local_tokenizer in (bundled_tokenizer, sibling_tokenizer):
        if local_tokenizer.is_dir():
            tokenizer_ref = local_tokenizer
            break
    handle._tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_ref),
        local_files_only=True,
    )
    handle.prepare_images = pi05_agent_class.prepare_images.__get__(handle, PolicyHandle)

    def get_language_inputs(
        self: PolicyHandle,
        batch: Dict[str, Any],
        batch_size: int,
        device: Any,
    ) -> tuple[Any, Any]:
        import torch

        state = batch.get(OBS_STATE)
        if state is None:
            raise ValueError("State is required for Pi0.5 language preprocessing")
        if state.ndim == 1:
            state = state.unsqueeze(0)
        tasks = batch.get("task")
        if isinstance(tasks, str):
            tasks = [tasks] * batch_size
        if not isinstance(tasks, list) or len(tasks) != batch_size:
            raise ValueError(f"Pi0.5 requires {batch_size} task instruction(s)")

        state_np = state.detach().to("cpu", dtype=torch.float32).numpy()
        bins = np.linspace(-1, 1, 256 + 1)[:-1]
        discrete_states = np.digitize(state_np, bins=bins) - 1
        prompts = []
        for task, discrete_state in zip(tasks, discrete_states, strict=True):
            cleaned = task.strip().replace("_", " ").replace("\n", " ")
            state_text = " ".join(map(str, discrete_state))
            prompts.append(f"Task: {cleaned}, State: {state_text};\nAction: ")

        tokenized = self._tokenizer(
            prompts,
            max_length=int(getattr(self.cfg.Model, "tokenizer_max_length", 200)),
            truncation=True,
            padding="max_length",
            padding_side="right",
            return_tensors="pt",
        )
        return (
            tokenized["input_ids"].to(device),
            tokenized["attention_mask"].to(device=device, dtype=torch.bool),
        )

    handle._get_language_inputs = get_language_inputs.__get__(handle, PolicyHandle)


def load_policy_handle(
    checkpoint_dir: str,
    *,
    device: Optional[str] = None,
    model_type: Optional[str] = None,
    expected_type: Optional[str] = None,
) -> PolicyHandle:
    """Reconstruct an inference-ready policy from a checkpoint directory.

    :param checkpoint_dir: Path to a step checkpoint root or ``pretrained_model`` directory.
    :param device: Torch device string; defaults to CUDA when available.
    :param model_type: Back-compatible type guard; inferred from ``config.json``.
    :param expected_type: Optional public type guard (``"act"`` / ``"pi05"``).
    :raises FileNotFoundError: If the directory is missing required artifacts.
    :raises ValueError: If the model type has no standalone loader.
    :return: A :class:`PolicyHandle` consumable by the runtime adapters.
    """
    checkpoint_path = resolve_pretrained_bundle_dir(checkpoint_dir)
    checkpoint_dir = str(checkpoint_path)
    config_path = os.path.join(checkpoint_dir, "config.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"missing config.json in {checkpoint_dir!r}")

    with open(config_path) as fh:
        actual_model_type = _canonical_model_type(str(json.load(fh).get("type", "")))

    for label, requested in (("model_type", model_type), ("expected_type", expected_type)):
        if requested is None:
            continue
        requested_type = _canonical_model_type(requested)
        if requested_type != actual_model_type:
            raise ValueError(
                f"{label}={requested!r} does not match checkpoint type "
                f"{actual_model_type!r} from {config_path}"
            )
    model_type = actual_model_type

    device = _default_device(device)
    cfg = _build_cfg(checkpoint_dir)

    if model_type == "act":
        model = _load_act_model(cfg, checkpoint_dir, device)
        image_features = {
            key: ft
            for key, ft in (cfg.Model.input_features or {}).items()
            if _is_visual(ft)
        }
    elif model_type in ("pi05", "pi0.5", "pi0_5"):  # noqa: PLR1714
        model = _load_pi05_model(cfg, checkpoint_dir, device)
        image_features = [
            key for key, ft in (cfg.Model.input_features or {}).items() if _is_visual(ft)
        ]
    else:
        raise ValueError(
            f"no standalone loader for model type {model_type!r} (expected 'act' or 'pi05')"
        )

    preprocessor, postprocessor = _load_processors(checkpoint_dir, device)
    robot_io = load_robot_io_from_checkpoint(checkpoint_dir)
    handle = PolicyHandle(
        model=model,
        cfg=cfg,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        image_features=image_features,
        device=device,
        checkpoint_dir=checkpoint_dir,
        model_type=model_type,
        robot_io=robot_io,
    )
    if model_type == "act":
        _attach_act_reference(handle)
    else:
        _attach_pi05_helpers(handle)
        _attach_pi05_reference(handle)
    return handle


def _attach_act_reference(handle: PolicyHandle) -> None:
    """Bind ``ACTAgent.predict_action_chunk`` as a parity reference.

    :param handle: The ACT :class:`PolicyHandle` to augment in place.
    """
    from sparkmind.learning.IL.agents.act_agent import ACTAgent

    handle.predict_action_chunk = ACTAgent.predict_action_chunk.__get__(
        handle, PolicyHandle
    )


def _attach_pi05_reference(handle: PolicyHandle) -> None:
    """Bind ``Pi05Agent._get_action_chunk`` as a parity reference.

    :param handle: The Pi0.5 :class:`PolicyHandle` to augment in place.
    """
    pi05_agent_class = _sparkmind_pi05_agent_class()

    handle._get_action_chunk = pi05_agent_class._get_action_chunk.__get__(
        handle, PolicyHandle
    )


def _sparkmind_pi05_agent_class() -> type[Any]:
    """Return the Pi0.5 agent class across SparkMind naming revisions."""
    module = importlib.import_module("sparkmind.learning.VLA.agents.pi05_agent")
    agent_class = getattr(module, "Pi05Agent", None) or getattr(module, "PI05Agent", None)
    if agent_class is None:
        raise ImportError("SparkMind does not expose Pi05Agent or PI05Agent")
    return agent_class


def _resolve_pi05_model_safetensors(checkpoint_dir: str | Path) -> Path:
    """Resolve Pi0.5 weights across SparkMind package-layout revisions."""
    candidates = (
        (
            "sparkmind.learning.VLA.trainers.pi_pretrained",
            "resolve_model_safetensors",
        ),
        (
            "sparkmind.learning.VLA.utils.pi_common",
            "resolve_pi_model_safetensors",
        ),
    )
    for module_name, function_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name and not module_name.startswith(exc.name):
                raise
            continue
        resolver = getattr(module, function_name, None)
        if callable(resolver):
            return Path(resolver(checkpoint_dir))
    raise ImportError("SparkMind does not expose a supported Pi0.5 safetensors resolver")


def _is_visual(feature: Any) -> bool:
    feature_type = getattr(feature, "type", None)
    return getattr(feature_type, "value", feature_type) == "VISUAL"
