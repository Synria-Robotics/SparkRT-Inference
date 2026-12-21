"""Parity smoke for the public Policy SDK facade.

Loads the real ACT and Pi0.5 checkpoints, drives one step through the new SDK
surface and through the underlying session with an equivalent hand-built policy
dict, and asserts identical actions (eager backend, fixed noise). It also checks
that public Policy.predict_chunk returns the same postprocessed environment
chunk as manual raw session prediction plus processor postprocess.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

import sparkrt
from sparkrt import Observation

DEFAULT_ACT_CHECKPOINT = os.environ.get("SPARKRT_ACT_CHECKPOINT")
DEFAULT_PI05_CHECKPOINT = os.environ.get("SPARKRT_PI05_CHECKPOINT")


def _rgb_chw_from_bgr_hwc_uint8(frame_u8):
    """Replicate Observation's conversion for the manual baseline."""
    t = torch.from_numpy(np.ascontiguousarray(frame_u8[..., [2, 1, 0]]))
    t = t.permute(2, 0, 1).to(torch.float32) / 255.0
    return t.contiguous()


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    else:
        value = np.asarray(value)
    if value.ndim >= 2 and value.shape[0] == 1:
        value = value[0]
    return value


def _require_checkpoint(value: str | None, *, model: str, env_var: str) -> str:
    if not value:
        raise SystemExit(
            f"provide --{model}-checkpoint or set {env_var} to a {model} "
            "pretrained_model directory"
        )
    if not Path(value).exists():
        raise SystemExit(f"{model} checkpoint does not exist: {value}")
    return value


def check_act(checkpoint: str):
    policy = sparkrt.load_policy(checkpoint, backend="eager")
    print("ACT camera_names:", policy.camera_names, "state_dim:", policy.state_dim,
          "requires_instruction:", policy.requires_instruction)
    (cam,) = policy.camera_names
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    state = rng.standard_normal(policy.state_dim).astype(np.float32)

    # SDK path
    policy.reset()
    obs_sdk = Observation(images={cam: frame}, state=state)
    a_sdk = policy.step(obs_sdk)

    # Manual baseline through the same session
    policy.session.reset()
    obs = {
        f"observation.images.{cam}": _rgb_chw_from_bgr_hwc_uint8(frame),
        "observation.state": torch.from_numpy(state),
    }
    a_manual = policy.session.select_action(obs)
    a_manual = _to_numpy(a_manual)

    mae = np.abs(a_sdk - a_manual).max()
    print(f"ACT max|Δ| = {mae:.3e}")
    assert mae == 0.0, "ACT SDK vs manual mismatch"

    policy.reset()
    chunk_sdk = policy.predict_chunk(obs_sdk)
    raw = policy.session.predict_chunk(obs)
    chunk_manual = _to_numpy(policy.session.processor.postprocess(raw))
    chunk_mae = np.abs(chunk_sdk - chunk_manual).max()
    print(f"ACT chunk max|Δ| = {chunk_mae:.3e}")
    assert chunk_mae == 0.0, "ACT SDK chunk vs manual mismatch"


def check_pi05(checkpoint: str):
    policy = sparkrt.load_policy(checkpoint, backend="eager")
    print("Pi0.5 camera_names:", policy.camera_names, "state_dim:", policy.state_dim,
          "requires_instruction:", policy.requires_instruction)
    rng = np.random.default_rng(1)
    frames = {
        cam: rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        for cam in policy.camera_names
    }
    state = rng.standard_normal(policy.state_dim).astype(np.float32)
    instr = "pick up the object and place it in the basket"

    torch.manual_seed(7)
    policy.reset()
    obs_sdk = Observation(images=frames, state=state, instruction=instr)
    a_sdk = policy.step(obs_sdk)

    torch.manual_seed(7)
    policy.session.reset()
    obs = {
        f"observation.images.{cam}": _rgb_chw_from_bgr_hwc_uint8(f)
        for cam, f in frames.items()
    }
    obs["observation.state"] = torch.from_numpy(state)
    obs["task"] = instr
    a_manual = policy.session.select_action(obs)
    a_manual = _to_numpy(a_manual)

    mae = np.abs(a_sdk - a_manual).max()
    print(f"Pi0.5 max|Δ| = {mae:.3e}")
    assert mae == 0.0, "Pi0.5 SDK vs manual mismatch"

    torch.manual_seed(11)
    policy.reset()
    chunk_sdk = policy.predict_chunk(obs_sdk)
    torch.manual_seed(11)
    raw = policy.session.predict_chunk(obs)
    chunk_manual = _to_numpy(policy.session.processor.postprocess(raw))
    chunk_mae = np.abs(chunk_sdk - chunk_manual).max()
    print(f"Pi0.5 chunk max|Δ| = {chunk_mae:.3e}")
    assert chunk_mae == 0.0, "Pi0.5 SDK chunk vs manual mismatch"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="both", choices=("act", "pi05", "both"))
    parser.add_argument(
        "--act-checkpoint",
        default=DEFAULT_ACT_CHECKPOINT,
        help="SparkMind2 ACT pretrained_model directory. "
        "Defaults to SPARKRT_ACT_CHECKPOINT when set.",
    )
    parser.add_argument(
        "--pi05-checkpoint",
        default=DEFAULT_PI05_CHECKPOINT,
        help="SparkMind2 Pi0.5 pretrained_model directory. "
        "Defaults to SPARKRT_PI05_CHECKPOINT when set.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.model in ("act", "both"):
        check_act(
            _require_checkpoint(
                args.act_checkpoint,
                model="act",
                env_var="SPARKRT_ACT_CHECKPOINT",
            )
        )
    if args.model in ("pi05", "both"):
        check_pi05(
            _require_checkpoint(
                args.pi05_checkpoint,
                model="pi05",
                env_var="SPARKRT_PI05_CHECKPOINT",
            )
        )
    print("PARITY OK")
