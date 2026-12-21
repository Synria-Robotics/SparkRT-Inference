"""Observation: the friendly, camera-name-keyed input to :class:`Policy`.

This is the SDK's input contract. A robot host builds an :class:`Observation`
from raw camera frames, the proprioceptive state vector and (for language-
conditioned policies) a task instruction, and hands it to ``policy.step``. The
SDK then converts it into the nested ``observation.images.*`` policy dict the
SparkMind2 preprocessor expects - so callers never deal with internal key names,
channel order, or dtype/range conversions.

Accepted image formats (per camera):

* NumPy ``ndarray`` or torch ``Tensor``.
* ``HWC`` (height, width, 3) **or** ``CHW`` (3, height, width). Layout is
  inferred from the channel position.
* ``uint8`` in ``[0, 255]`` (divided by 255) **or** floating point already in
  ``[0, 1]``.
* BGR channel order by default, matching OpenCV. Omit the batch dimension.

The state vector is any 1-D array/tensor of length ``state_dim``; it is passed
through to the preprocessor, which applies the checkpoint's normalization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

_IMAGES_PREFIX = "observation.images."
_STATE_KEY = "observation.state"
_TASK_KEY = "task"


def _camera_short_name(full_key: str) -> str:
    """``observation.images.image`` -> ``image`` (else the key unchanged)."""
    if full_key.startswith(_IMAGES_PREFIX):
        return full_key[len(_IMAGES_PREFIX) :]
    return full_key


def _to_chw_float_image(value: Any, *, camera: str) -> Any:
    """Convert one BGR camera frame to RGB torch ``float32`` ``CHW`` in ``[0, 1]``."""
    import torch

    if isinstance(value, torch.Tensor):
        img = value
    else:
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - numpy is ubiquitous
            raise TypeError(
                f"camera {camera!r}: image must be a torch.Tensor or numpy.ndarray, "
                f"got {type(value)!r}"
            ) from exc
        if not isinstance(value, np.ndarray):
            raise TypeError(
                f"camera {camera!r}: image must be a torch.Tensor or numpy.ndarray, "
                f"got {type(value)!r}"
            )
        img = torch.from_numpy(np.ascontiguousarray(value))

    if img.ndim != 3:
        raise ValueError(
            f"camera {camera!r}: expected a 3-D image (HWC or CHW), got shape "
            f"{tuple(img.shape)}"
        )

    # Infer layout: prefer an explicit channel-first 3, otherwise channel-last 3.
    if img.shape[0] == 3 and img.shape[-1] != 3:
        img = img[[2, 1, 0], ...]  # BGR CHW -> RGB CHW
    elif img.shape[-1] == 3:
        img = img[..., [2, 1, 0]].permute(2, 0, 1)  # BGR HWC -> RGB CHW
    elif img.shape[0] == 3:
        img = img[[2, 1, 0], ...]  # BGR CHW -> RGB CHW (square-ish edge case)
    else:
        raise ValueError(
            f"camera {camera!r}: cannot find a size-3 channel axis in image of "
            f"shape {tuple(img.shape)} (expected HWC or CHW BGR)"
        )

    if not torch.is_floating_point(img):
        # Integer images (e.g. uint8 camera frames) are scaled to [0, 1].
        img = img.to(torch.float32) / 255.0
    else:
        img = img.to(torch.float32)

    return img.contiguous()


@dataclass
class Observation:
    """A single timestep of policy input, keyed by friendly camera names.

    :param images: Mapping of camera name to a frame. Camera names are the short
        names reported by :attr:`Policy.camera_names` (e.g. ``"image"``,
        ``"image2"`` for Pi0.5; ``"top"`` for ACT). For a single-camera policy a
        bare array/tensor may be passed instead of a one-entry dict.
    :param state: The proprioceptive state vector, length ``state_dim``.
    :param instruction: Natural-language task string. Required for language-
        conditioned policies (Pi0.5); ignored by policies that take no prompt
        (ACT).
    """

    images: Any
    state: Any = None
    instruction: Optional[str] = None
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_policy_dict(
        self,
        camera_keys: tuple[str, ...],
        *,
        requires_instruction: bool,
        state_dim: int = 0,
    ) -> Dict[str, Any]:
        """Build the nested policy-format observation dict for the preprocessor.

        :param camera_keys: Full ``observation.images.*`` keys this policy
            consumes, in order (from :attr:`Capabilities.camera_keys`).
        :param requires_instruction: Whether this policy needs a language prompt.
        :param state_dim: Expected state length (``0`` if the policy takes none).
        :raises ValueError: On a missing/unexpected camera, missing instruction,
            or a state mismatch.
        """
        import torch

        short_to_full = {_camera_short_name(k): k for k in camera_keys}

        # Normalize the images argument into a {short_name: frame} mapping.
        if isinstance(self.images, dict):
            provided = dict(self.images)
        else:
            if len(camera_keys) != 1:
                raise ValueError(
                    f"this policy has {len(camera_keys)} cameras "
                    f"{tuple(short_to_full)}; pass images as a dict keyed by "
                    f"camera name, not a bare array"
                )
            provided = {next(iter(short_to_full)): self.images}

        out: Dict[str, Any] = {}
        seen: set[str] = set()
        for name, frame in provided.items():
            short = _camera_short_name(name)
            full = short_to_full.get(short)
            if full is None:
                raise ValueError(
                    f"unknown camera {name!r}; this policy expects "
                    f"{tuple(short_to_full)}"
                )
            out[full] = _to_chw_float_image(frame, camera=short)
            seen.add(short)

        missing = set(short_to_full) - seen
        if missing:
            raise ValueError(
                f"missing camera frame(s): {sorted(missing)}; this policy "
                f"expects {tuple(short_to_full)}"
            )

        if self.state is not None:
            state = self.state
            if not isinstance(state, torch.Tensor):
                import numpy as np

                state = torch.from_numpy(np.ascontiguousarray(state))
            state = state.to(torch.float32).reshape(-1)
            if state_dim and state.shape[0] != state_dim:
                raise ValueError(
                    f"state has length {state.shape[0]}, expected {state_dim}"
                )
            out[_STATE_KEY] = state
        elif state_dim:
            raise ValueError(f"this policy requires a state vector of length {state_dim}")

        if requires_instruction:
            if not self.instruction:
                raise ValueError(
                    "this policy is language-conditioned; provide an instruction"
                )
            out[_TASK_KEY] = self.instruction

        for key, value in self.extras.items():
            out.setdefault(key, value)

        return out


def coerce_observation(obs: Any) -> Observation:
    """Accept an :class:`Observation` or a friendly dict and return an Observation.

    A plain dict may use the keys ``images``, ``state``/``robot_state`` and
    ``instruction``/``task``. Anything else is treated as the ``images`` value of
    a single-camera observation only when it is an array/tensor.
    """
    if isinstance(obs, Observation):
        return obs
    if isinstance(obs, dict):
        if "images" in obs:
            return Observation(
                images=obs["images"],
                state=obs.get("state", obs.get("robot_state")),
                instruction=obs.get("instruction", obs.get("task")),
            )
        raise ValueError(
            "observation dict must contain an 'images' key; got keys "
            f"{sorted(obs)}"
        )
    raise TypeError(
        f"expected an Observation or a dict, got {type(obs)!r}"
    )
