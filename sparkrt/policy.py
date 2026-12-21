"""Policy: the high-level, batteries-included inference handle.

``Policy`` is what :func:`sparkrt.load_policy` and
:func:`sparkrt.from_sparkmind_agent` return. It wraps the lower-level
:class:`~sparkrt.session.InferenceSession` with an ergonomic surface:

* :meth:`step` takes an :class:`~sparkrt.observation.Observation` (friendly,
  camera-name-keyed) and returns a single environment action as a NumPy array.
* Discovery properties (:attr:`camera_names`, :attr:`state_dim`,
  :attr:`requires_instruction`, ...) let a host build correct observations
  without reading the checkpoint config.

The raw :class:`~sparkrt.session.InferenceSession` remains available via
:attr:`session` for parity checks, benchmarking, or advanced control.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from sparkrt.observation import Observation, _camera_short_name, coerce_observation
from sparkrt.session import InferenceSession


@dataclass(frozen=True)
class PolicyMetadata:
    """Public metadata describing a loaded policy."""

    model_type: Optional[str]
    checkpoint_dir: Optional[str]
    camera_names: tuple[str, ...]
    state_dim: int
    action_dim: int
    chunk_size: int
    n_action_steps: int
    num_inference_steps: int
    device: Optional[str] = None
    preset: Optional[str] = None
    backend: Optional[str] = None
    robot_io: Optional[Mapping[str, Any]] = None


def _to_numpy(value: Any, *, squeeze_batch: bool = False) -> Any:
    """Return ``value`` as a NumPy array, detaching torch tensors if needed."""
    try:
        import torch
    except ImportError:  # pragma: no cover
        torch = None  # type: ignore[assignment]
    if torch is not None and isinstance(value, torch.Tensor):
        value = value.detach().to("cpu").numpy()
    else:
        try:
            import numpy as np

            if not isinstance(value, np.ndarray):
                value = np.asarray(value)
        except Exception:
            return value
    if squeeze_batch and getattr(value, "ndim", 0) >= 2 and value.shape[0] == 1:
        value = value[0]
    return value


def _stack_chunks(values: list[Any]) -> Any:
    """Stack timestep-wise postprocessed actions into a public chunk."""
    try:
        import torch

        if values and all(isinstance(v, torch.Tensor) for v in values):
            return torch.stack(values, dim=1)
    except ImportError:  # pragma: no cover
        pass

    import numpy as np

    return np.stack([_to_numpy(v) for v in values], axis=1)


class Policy:
    """Ergonomic inference handle around an :class:`InferenceSession`.

    :param session: The constructed inference session.
    :param model_type: Optional model-type tag (``"act"`` / ``"pi05"``) for
        :attr:`model_type`; inferred from the session adapter when omitted.
    """

    def __init__(
        self,
        session: InferenceSession,
        *,
        model_type: Optional[str] = None,
        checkpoint_dir: Optional[str] = None,
        device: Optional[str] = None,
        preset: Optional[str] = None,
        backend: Optional[str] = None,
        robot_io: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self._session: Optional[InferenceSession] = session
        self._caps = session.caps
        self._model_type = model_type
        self._checkpoint_dir = checkpoint_dir
        self._device = device
        self._preset = preset
        self._backend = backend
        self._robot_io = dict(robot_io) if robot_io is not None else None
        self._closed = False

    # -- discovery --------------------------------------------------------

    @property
    def session(self) -> InferenceSession:
        """The underlying :class:`InferenceSession` (advanced / parity use)."""
        self._raise_if_closed()
        assert self._session is not None
        return self._session

    @property
    def model_type(self) -> Optional[str]:
        """Model-type tag, e.g. ``"act"`` or ``"pi05"`` (may be ``None``)."""
        return self._model_type

    @property
    def camera_names(self) -> tuple[str, ...]:
        """Friendly camera names this policy consumes, in order."""
        return tuple(_camera_short_name(k) for k in self._caps.camera_keys)

    @property
    def state_dim(self) -> int:
        """Length of the proprioceptive state vector (``0`` if unused)."""
        return self._caps.state_dim

    @property
    def requires_instruction(self) -> bool:
        """Whether :meth:`step` needs a language ``instruction``."""
        return self._caps.requires_prompt

    @property
    def action_dim(self) -> int:
        """Dimensionality of a single environment action."""
        return self._caps.action_dim

    @property
    def n_action_steps(self) -> int:
        """Actions served from each predicted chunk before re-querying."""
        return self._caps.n_action_steps

    @property
    def chunk_size(self) -> int:
        """Length of an action chunk the model predicts at once."""
        return self._caps.chunk_size

    @property
    def num_inference_steps(self) -> int:
        """Sampling-loop iterations (1 for single-shot models like ACT)."""
        return self._caps.num_inference_steps

    @property
    def metadata(self) -> PolicyMetadata:
        """Metadata useful for service wiring, validation, and observability."""
        return PolicyMetadata(
            model_type=self._model_type,
            checkpoint_dir=self._checkpoint_dir,
            camera_names=self.camera_names,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            chunk_size=self.chunk_size,
            n_action_steps=self.n_action_steps,
            num_inference_steps=self.num_inference_steps,
            device=self._device,
            preset=self._preset,
            backend=self._backend,
            robot_io=dict(self._robot_io) if self._robot_io is not None else None,
        )

    # -- lifecycle --------------------------------------------------------

    def reset(self, instruction: Optional[str] = None) -> None:
        """Reset per-episode state. Call whenever the environment resets.

        :param instruction: Reserved for future cross-step prompt caching; the
            prompt is currently carried per-observation, so this is a no-op
            beyond clearing the action queue.
        """
        self._raise_if_closed()
        assert self._session is not None
        self._session.reset(task=instruction)

    def warmup(self, obs: Any, *, noise: Any = None) -> None:
        """Run one chunk prediction, then reset all per-episode runtime state."""
        try:
            self.predict_chunk(obs, noise=noise)
        finally:
            self.reset()

    def close(self) -> None:
        """Release Python references owned by this policy handle."""
        if self._closed:
            return
        self._closed = True
        self._session = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def unload(self) -> None:
        """Alias for :meth:`close`."""
        self.close()

    def __enter__(self) -> "Policy":
        self._raise_if_closed()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # -- inference --------------------------------------------------------

    def step(self, obs: Any, *, noise: Any = None) -> Any:
        """Return one environment action for ``obs`` as a NumPy array.

        :param obs: An :class:`~sparkrt.observation.Observation` (or a friendly
            dict with ``images`` / ``state`` / ``instruction`` keys).
        :param noise: Optional seeded noise for reproducible sampling.
        """
        self._raise_if_closed()
        policy_obs = self._build_policy_obs(obs)
        assert self._session is not None
        action = self._session.select_action(policy_obs, noise=noise)
        return _to_numpy(action, squeeze_batch=True)

    def predict_chunk(self, obs: Any, *, noise: Any = None) -> Any:
        """Predict a postprocessed environment-space action chunk.

        This public SDK method returns actions ready for a host-managed action
        queue. Raw model-space chunks remain available through
        ``policy.session.predict_chunk(...)`` for parity and benchmark code.
        """
        self._raise_if_closed()
        policy_obs = self._build_policy_obs(obs)
        assert self._session is not None
        raw = self._session.predict_chunk(policy_obs, noise=noise)
        chunk = self._postprocess_chunk(raw)
        return _to_numpy(chunk, squeeze_batch=True)

    # -- internal ---------------------------------------------------------

    def _raise_if_closed(self) -> None:
        if self._closed:
            raise RuntimeError("policy is closed")

    def _build_policy_obs(self, obs: Any) -> dict:
        observation: Observation = coerce_observation(obs)
        return observation.to_policy_dict(
            self._caps.camera_keys,
            requires_instruction=self._caps.requires_prompt,
            state_dim=self._caps.state_dim,
        )

    def _postprocess_chunk(self, raw: Any) -> Any:
        assert self._session is not None
        try:
            return self._session.processor.postprocess(raw)
        except Exception:
            pass

        pieces = []
        for idx in range(self._caps.chunk_size):
            pieces.append(self._session.processor.postprocess(raw[:, idx]))
        return _stack_chunks(pieces)
