"""Shared offline inputs and prediction checks for the two standalone demos."""

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

# Use this checkout even if a different SparkRT is installed in the environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from sparkmind.utils.type_utils import FeatureType, ModelFeature

from sparkrt import Observation, from_sparkmind_agent
from sparkrt.__main__ import print_prediction

SIZE = 64
DIM = 7
IMAGE = "observation.images.cam_head"
STATE = "observation.state"


class DemoAgent:
    """Minimal in-memory agent for the SDK. Synthetic inputs are already scaled."""

    def __init__(self, config, model, device):
        self.cfg = SimpleNamespace(Model=config)
        self.model = model.eval().to(device)
        self.device = device
        self.image_features = {IMAGE: config.input_features[IMAGE]}

    def _core_model(self):
        return self.model

    def preprocessor(self, obs):
        return {
            k: v.unsqueeze(0).to(self.device) if torch.is_tensor(v) else v
            for k, v in obs.items()
        }

    @staticmethod
    def postprocessor(action):
        return action


def observation(frame, instruction):
    # A moving orange square in a BGR frame, plus seven synthetic state values.
    image = np.full((SIZE, SIZE, 3), 32, dtype=np.uint8)
    x = (frame * 3) % (SIZE - 12)
    image[26:38, x:x + 12] = (30, 150, 255)
    state = np.sin(np.arange(DIM, dtype=np.float32) + frame * 0.1)
    return Observation(images={"cam_head": image}, state=state, instruction=instruction)


def run(name, build_agent, *, chunk_size, instruction=None):
    parser = argparse.ArgumentParser(description=f"Offline {name} demo with random weights")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--frames", type=int, default=10, help="Number of predictions after warmup")
    if instruction is not None:
        parser.add_argument("--instruction", default=instruction)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    instruction = getattr(args, "instruction", None)
    if instruction is not None and not instruction.strip():
        parser.error("--instruction cannot be empty")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Try --device cpu.")
    print(f"{name} | {device} | random weights, synthetic inputs, no robot control",
          file=sys.stderr, flush=True)
    if instruction:
        print(f"Task: {instruction}", file=sys.stderr)
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    state = ModelFeature(FeatureType.STATE, (DIM,))
    config = SimpleNamespace(
        type=name, chunk_size=chunk_size, n_action_steps=chunk_size,
        input_features={STATE: state, IMAGE: ModelFeature(FeatureType.VISUAL, (3, SIZE, SIZE))},
        output_features={"action": ModelFeature(FeatureType.ACTION, (DIM,))},
    )
    agent = build_agent(config, device)
    with from_sparkmind_agent(agent, device=device) as policy:
        expected_shape = (policy.chunk_size, policy.action_dim)
        policy.predict_chunk(observation(0, instruction))  # Untimed warmup
        elapsed = 0.0
        for frame in range(1, args.frames + 1):
            obs = observation(frame, instruction)
            start = perf_counter()
            actions = policy.predict_chunk(obs)  # NumPy output synchronizes the device.
            elapsed += perf_counter() - start
            if actions.shape != expected_shape:
                raise RuntimeError(f"Frame {frame}: expected {expected_shape}, got {actions.shape}")
            if not np.isfinite(actions).all():
                raise RuntimeError(f"Non-finite action on frame {frame}")
            print_prediction(actions)
        print(f"PASS | {args.frames} frames | {elapsed * 1000 / args.frames:.2f} ms/frame "
              f"| {args.frames / elapsed:.1f} FPS (demo only)", file=sys.stderr)
