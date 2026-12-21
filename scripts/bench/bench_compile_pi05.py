"""End-to-end eval of the torch.compile backend for Pi0.5.

Compares eager / cudagraph / torchcompile on the real predict_chunk path:
  * action-MAE of each backend vs the eager reference (correctness gate)
  * ms/chunk latency (the win)

    CUDA_VISIBLE_DEVICES=0 \
        python scripts/bench/bench_compile_pi05.py --checkpoint /path/to/pi05/pretrained_model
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


def _obs() -> dict:
    return {
        "observation.images.image": torch.rand(3, 256, 256, dtype=torch.float32),
        "observation.images.image2": torch.rand(3, 256, 256, dtype=torch.float32),
        "observation.state": torch.randn(8, dtype=torch.float32),
        "task": "pick up the object and place it in the basket",
    }


def _bench(session, obs, *, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        session.predict_chunk(obs)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        session.predict_chunk(obs)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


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
        raise SystemExit("requires CUDA")
    if not args.checkpoint:
        raise SystemExit(
            "provide --checkpoint or set SPARKRT_PI05_CHECKPOINT to a Pi0.5 "
            "pretrained_model directory"
        )
    if not Path(args.checkpoint).exists():
        raise SystemExit(f"checkpoint does not exist: {args.checkpoint}")

    handle = load_policy_handle(args.checkpoint, device="cuda")
    obs = _obs()

    # Seeded reference chunk from the eager backend.
    torch.manual_seed(0)
    ref_policy = sparkrt.from_sparkmind_agent(handle, backend="eager")
    ref_session = ref_policy.session
    noise = handle._core_model().sample_noise(
        (1, int(handle.cfg.Model.chunk_size), int(handle.cfg.Model.max_action_dim)),
        "cuda",
    )
    ref = ref_session.predict_chunk(obs, noise=noise).float()

    results = {}
    for backend in ("eager", "cudagraph", "torchcompile"):
        policy = sparkrt.from_sparkmind_agent(handle, backend=backend)
        session = policy.session
        # compile/capture warmup happens inside predict_chunk; bench handles it.
        out = session.predict_chunk(obs, noise=noise).float()
        mae = (out - ref).abs().mean().item()
        rel = mae / ref.abs().mean().item()
        ms = _bench(session, obs, warmup=8 if backend == "torchcompile" else 5, iters=50)
        results[backend] = (ms, mae, rel)
        print(f"[compile] {backend:<13} {ms:7.2f} ms/chunk  MAE={mae:.3e}  relMAE={rel:.3e}")

    base = results["cudagraph"][0]
    tc = results["torchcompile"][0]
    print(f"[compile] torchcompile speedup vs cudagraph : {base / tc:5.2f}x")
    print(f"[compile] torchcompile speedup vs eager     : {results['eager'][0] / tc:5.2f}x")


if __name__ == "__main__":
    main()
