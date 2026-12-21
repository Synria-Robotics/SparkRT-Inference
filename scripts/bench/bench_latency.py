"""Latency benchmark: eager vs CUDA-graph denoising for Pi0.5.

Loads the Pi0.5 checkpoint and times ``predict_chunk`` (the full per-chunk path:
prefill + N denoise steps) for the eager and cudagraph backends. The cudagraph
backend captures the fixed-shape expert forward once and replays it, removing
per-step CPU launch overhead from the denoise loop.

Run from the repository root in a CUDA-enabled environment::

    CUDA_VISIBLE_DEVICES=0 \
        python scripts/bench/bench_latency.py --checkpoint /path/to/pi05/pretrained_model
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sparkrt
from sparkrt.io import load_policy_handle

DEFAULT_PI05_CHECKPOINT = os.environ.get("SPARKRT_PI05_CHECKPOINT")


def _sample_obs() -> dict:
    return {
        "observation.images.image": torch.rand(3, 256, 256, dtype=torch.float32),
        "observation.images.image2": torch.rand(3, 256, 256, dtype=torch.float32),
        "observation.state": torch.randn(8, dtype=torch.float32),
        "task": "pick up the object and place it in the basket",
    }


def _bench(session, obs, *, warmup: int = 5, iters: int = 50) -> float:
    for _ in range(warmup):
        session.predict_chunk(obs)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        session.predict_chunk(obs)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1e3  # ms/chunk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_PI05_CHECKPOINT,
        help="SparkMind2 Pi0.5 pretrained_model directory. "
        "Defaults to SPARKRT_PI05_CHECKPOINT when set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("latency bench requires a CUDA GPU")
    if not args.checkpoint:
        raise SystemExit(
            "provide --checkpoint or set SPARKRT_PI05_CHECKPOINT to a Pi0.5 "
            "pretrained_model directory"
        )
    if not Path(args.checkpoint).exists():
        raise SystemExit(f"checkpoint does not exist: {args.checkpoint}")

    handle = load_policy_handle(args.checkpoint, device="cuda")
    obs = _sample_obs()

    results = {}
    for backend in ("eager", "cudagraph"):
        policy = sparkrt.from_sparkmind_agent(handle, backend=backend)
        session = policy.session
        results[backend] = _bench(session, obs)

    eager_ms = results["eager"]
    graph_ms = results["cudagraph"]
    speedup = eager_ms / graph_ms if graph_ms > 0 else float("nan")
    print(f"[bench] pi05 num_inference_steps={handle.cfg.Model.num_inference_steps}")
    print(f"[bench] eager     : {eager_ms:7.3f} ms/chunk")
    print(f"[bench] cudagraph : {graph_ms:7.3f} ms/chunk")
    print(f"[bench] speedup   : {speedup:5.2f}x")


if __name__ == "__main__":
    main()
