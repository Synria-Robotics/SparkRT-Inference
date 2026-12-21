"""Tests for the SDK observation layer and Policy facade.

These validate the friendly ``Observation`` -> policy-dict conversion (camera
name mapping, HWC->CHW, uint8->[0,1], validation errors) and the ``Policy``
discovery surface, using a tiny fake session so no checkpoint is required.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from sparkrt.core.adapter import Capabilities
from sparkrt.observation import Observation, coerce_observation
from sparkrt.policy import Policy


PI05_CAMS = ("observation.images.image", "observation.images.image2")
ACT_CAMS = ("observation.images.top",)


def test_uint8_hwc_numpy_converts_bgr_to_rgb_chw_float_unit_range():
    frame = np.zeros((8, 6, 3), dtype=np.uint8)
    frame[..., 0] = 255  # B channel in public OpenCV-style input.
    obs = Observation(images={"top": frame}, state=np.zeros(14, dtype=np.float32))
    out = obs.to_policy_dict(ACT_CAMS, requires_instruction=False, state_dim=14)

    img = out["observation.images.top"]
    assert img.dtype == torch.float32
    assert tuple(img.shape) == (3, 8, 6)  # CHW
    assert torch.allclose(img[0], torch.zeros_like(img[0]))  # RGB R channel
    assert torch.allclose(img[1], torch.zeros_like(img[1]))  # RGB G channel
    assert torch.allclose(img[2], torch.ones_like(img[2]))  # RGB B channel
    assert out["observation.state"].shape == (14,)
    assert "task" not in out  # ACT: no instruction key


def test_float_chw_passthrough_layout():
    frame = torch.rand(3, 16, 12)  # already CHW float
    obs = Observation(images={"top": frame})
    out = obs.to_policy_dict(ACT_CAMS, requires_instruction=False)
    assert tuple(out["observation.images.top"].shape) == (3, 16, 12)


def test_pi05_multicamera_and_instruction():
    obs = Observation(
        images={
            "image": np.zeros((4, 4, 3), dtype=np.uint8),
            "image2": np.zeros((4, 4, 3), dtype=np.uint8),
        },
        state=np.zeros(8, dtype=np.float32),
        instruction="pick up the cube",
    )
    out = obs.to_policy_dict(PI05_CAMS, requires_instruction=True, state_dim=8)
    assert set(out) == {
        "observation.images.image",
        "observation.images.image2",
        "observation.state",
        "task",
    }
    assert out["task"] == "pick up the cube"


def test_full_camera_key_alias_is_accepted():
    obs = Observation(
        images={"observation.images.top": np.zeros((4, 4, 3), dtype=np.uint8)},
        state=np.zeros(14, dtype=np.float32),
    )
    out = obs.to_policy_dict(ACT_CAMS, requires_instruction=False, state_dim=14)
    assert "observation.images.top" in out


def test_missing_instruction_raises():
    obs = Observation(images={"image": np.zeros((4, 4, 3), dtype=np.uint8),
                              "image2": np.zeros((4, 4, 3), dtype=np.uint8)},
                      state=np.zeros(8, dtype=np.float32))
    with pytest.raises(ValueError, match="instruction"):
        obs.to_policy_dict(PI05_CAMS, requires_instruction=True, state_dim=8)


def test_missing_camera_raises():
    obs = Observation(images={"image": np.zeros((4, 4, 3), dtype=np.uint8)},
                      state=np.zeros(8, dtype=np.float32), instruction="go")
    with pytest.raises(ValueError, match="missing camera"):
        obs.to_policy_dict(PI05_CAMS, requires_instruction=True, state_dim=8)


def test_unknown_camera_raises():
    obs = Observation(images={"wrist": np.zeros((4, 4, 3), dtype=np.uint8)})
    with pytest.raises(ValueError, match="unknown camera"):
        obs.to_policy_dict(ACT_CAMS, requires_instruction=False)


def test_state_dim_mismatch_raises():
    obs = Observation(images={"top": np.zeros((4, 4, 3), dtype=np.uint8)},
                      state=np.zeros(5, dtype=np.float32))
    with pytest.raises(ValueError, match="expected 14"):
        obs.to_policy_dict(ACT_CAMS, requires_instruction=False, state_dim=14)


def test_single_camera_accepts_bare_array():
    obs = Observation(images=np.zeros((4, 4, 3), dtype=np.uint8))
    out = obs.to_policy_dict(ACT_CAMS, requires_instruction=False)
    assert "observation.images.top" in out


def test_bare_array_rejected_for_multicamera():
    obs = Observation(images=np.zeros((4, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="dict keyed by camera name"):
        obs.to_policy_dict(PI05_CAMS, requires_instruction=True)


def test_coerce_observation_from_dict():
    obs = coerce_observation(
        {"images": {"top": np.zeros((4, 4, 3), dtype=np.uint8)}, "state": np.zeros(14)}
    )
    assert isinstance(obs, Observation)
    assert "top" in obs.images


# -- Policy facade ----------------------------------------------------------


class _FakeSession:
    """Minimal InferenceSession stand-in exercising the Policy surface."""

    def __init__(self, caps: Capabilities) -> None:
        self.caps = caps
        self.last_obs = None
        self.processor = self

    def select_action(self, obs, *, noise=None):
        self.last_obs = obs
        return torch.zeros(1, self.caps.action_dim)

    def predict_chunk(self, obs, *, noise=None):
        self.last_obs = obs
        return torch.zeros(1, self.caps.chunk_size, self.caps.action_dim)

    def postprocess(self, value):
        return value + 1

    def reset(self, task=None):
        self.reset_task = task


def _pi05_caps():
    return Capabilities(
        requires_prompt=True,
        is_iterative=True,
        num_inference_steps=10,
        chunk_size=50,
        n_action_steps=50,
        action_dim=7,
        supports_temporal_ensemble=False,
        camera_keys=PI05_CAMS,
        state_dim=8,
    )


def test_policy_discovery_properties():
    policy = Policy(_FakeSession(_pi05_caps()), model_type="pi05")
    assert policy.model_type == "pi05"
    assert policy.camera_names == ("image", "image2")
    assert policy.state_dim == 8
    assert policy.requires_instruction is True
    assert policy.action_dim == 7


def test_policy_step_returns_numpy_and_builds_policy_dict():
    session = _FakeSession(_pi05_caps())
    policy = Policy(session, model_type="pi05")
    action = policy.step(
        Observation(
            images={"image": np.zeros((4, 4, 3), dtype=np.uint8),
                    "image2": np.zeros((4, 4, 3), dtype=np.uint8)},
            state=np.zeros(8, dtype=np.float32),
            instruction="go",
        )
    )
    assert isinstance(action, np.ndarray)
    assert action.shape == (7,)
    assert "observation.images.image" in session.last_obs
    assert session.last_obs["task"] == "go"


def test_policy_predict_chunk_returns_postprocessed_numpy_env_chunk():
    session = _FakeSession(_pi05_caps())
    policy = Policy(session, model_type="pi05")
    chunk = policy.predict_chunk(
        Observation(
            images={
                "image": np.zeros((4, 4, 3), dtype=np.uint8),
                "image2": np.zeros((4, 4, 3), dtype=np.uint8),
            },
            state=np.zeros(8, dtype=np.float32),
            instruction="go",
        )
    )
    assert isinstance(chunk, np.ndarray)
    assert chunk.shape == (50, 7)
    assert np.all(chunk == 1)


def test_policy_context_warmup_metadata_and_close():
    session = _FakeSession(_pi05_caps())
    policy = Policy(
        session,
        model_type="pi05",
        checkpoint_dir="/tmp/pretrained_model",
        device="cuda:0",
        preset="quality",
        backend="torchcompile",
        robot_io={"robot": "test"},
    )
    assert policy.metadata.model_type == "pi05"
    assert policy.metadata.checkpoint_dir == "/tmp/pretrained_model"
    assert policy.metadata.robot_io == {"robot": "test"}
    with policy as handle:
        handle.warmup(
            Observation(
                images={
                    "image": np.zeros((4, 4, 3), dtype=np.uint8),
                    "image2": np.zeros((4, 4, 3), dtype=np.uint8),
                },
                state=np.zeros(8, dtype=np.float32),
                instruction="go",
            )
        )
    with pytest.raises(RuntimeError, match="closed"):
        policy.step(
            Observation(
                images={
                    "image": np.zeros((4, 4, 3), dtype=np.uint8),
                    "image2": np.zeros((4, 4, 3), dtype=np.uint8),
                },
                state=np.zeros(8, dtype=np.float32),
                instruction="go",
            )
        )
