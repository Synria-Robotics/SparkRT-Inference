#!/usr/bin/env python
"""Dev-only Pi0.5 runtime latency / memory / parity benchmark."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch

import sparkrt
from sparkrt.io import load_policy_handle


DEFAULT_PI05_CHECKPOINT = os.environ.get("SPARKRT_PI05_CHECKPOINT")


_PI05_RUNTIME_ENV_KEYS = (
    "SPARKRT_PI05_NUM_STEPS",
    "SPARKRT_PI05_SCHEDULE",
    "SPARKRT_PI05_SOLVER",
)


@contextmanager
def _pi05_runtime_env(
    num_steps: int | None,
    schedule: str | None,
    solver: str | None,
    *,
    clear: bool = False,
):
    old = {key: os.environ.get(key) for key in _PI05_RUNTIME_ENV_KEYS}
    try:
        if clear:
            for key in _PI05_RUNTIME_ENV_KEYS:
                os.environ.pop(key, None)
        if num_steps is not None:
            os.environ["SPARKRT_PI05_NUM_STEPS"] = str(num_steps)
        if schedule is not None:
            os.environ["SPARKRT_PI05_SCHEDULE"] = schedule
        if solver is not None:
            os.environ["SPARKRT_PI05_SOLVER"] = solver
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _obs(device: str = "cpu") -> dict[str, Any]:
    generator = torch.Generator(device="cpu").manual_seed(20260607)
    return {
        "observation.images.image": torch.rand(
            3, 256, 256, dtype=torch.float32, generator=generator
        ),
        "observation.images.image2": torch.rand(
            3, 256, 256, dtype=torch.float32, generator=generator
        ),
        "observation.state": torch.randn(8, dtype=torch.float32, generator=generator),
        "task": "pick up the object and place it in the basket",
    }


def _gb(value: int) -> float:
    return round(value / (1024**3), 4)


def _memory() -> dict[str, float]:
    torch.cuda.synchronize()
    return {
        "allocated_gb": _gb(torch.cuda.memory_allocated()),
        "reserved_gb": _gb(torch.cuda.memory_reserved()),
        "max_allocated_gb": _gb(torch.cuda.max_memory_allocated()),
        "max_reserved_gb": _gb(torch.cuda.max_memory_reserved()),
    }


def _noise(handle: Any, device: str) -> Any:
    model = handle._core_model()
    return model.sample_noise(
        (
            1,
            int(handle.cfg.Model.chunk_size),
            int(handle.cfg.Model.max_action_dim),
        ),
        device,
    )


def _measure(session: Any, obs: dict[str, Any], noise: Any, *, iters: int) -> float:
    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(iters):
            session.predict_chunk(obs, noise=noise)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / iters


def _benchmark_backend(
    *,
    checkpoint: str,
    backend: str,
    device: str,
    warmup: int,
    iters: int,
    repeats: int,
    ref_chunk: Any,
    compile_mode: str | None,
) -> dict[str, Any]:
    if compile_mode:
        os.environ["SPARKRT_COMPILE_MODE"] = compile_mode

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    obs = _obs()
    handle = load_policy_handle(checkpoint, device=device)
    after_load = _memory()
    policy = sparkrt.from_sparkmind_agent(handle, backend=backend, device=device)
    session = policy.session
    torch.manual_seed(20260607)
    noise = _noise(handle, device)

    with torch.inference_mode():
        out = session.predict_chunk(obs, noise=noise).float()
    mae = (out - ref_chunk).abs().mean().item()
    max_abs = (out - ref_chunk).abs().max().item()
    rel_mae = mae / max(ref_chunk.abs().mean().item(), 1e-12)

    with torch.inference_mode():
        for _ in range(warmup):
            session.predict_chunk(obs, noise=noise)
    torch.cuda.synchronize()
    after_warmup = _memory()

    samples = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeats):
        samples.append(_measure(session, obs, noise, iters=iters))
    steady_memory = _memory()

    return {
        "backend": backend,
        "compile_mode": compile_mode if backend == "torchcompile" else None,
        "mae_vs_eager": mae,
        "max_abs_vs_eager": max_abs,
        "rel_mae_vs_eager": rel_mae,
        "latency_ms_per_chunk": {
            "mean": statistics.fmean(samples),
            "stdev": statistics.stdev(samples) if len(samples) > 1 else 0.0,
            "samples": samples,
            "iters_per_sample": iters,
        },
        "memory_after_load": after_load,
        "memory_after_warmup": after_warmup,
        "memory_steady": steady_memory,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_PI05_CHECKPOINT,
        help="SparkMind2 Pi0.5 pretrained_model directory. "
        "Defaults to SPARKRT_PI05_CHECKPOINT when set.",
    )
    parser.add_argument(
        "--backend",
        default="eager,cudagraph,torchcompile",
        help="Comma-separated backends: eager,cudagraph,torchcompile.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--compile-mode",
        default=os.environ.get("SPARKRT_COMPILE_MODE", "max-autotune-no-cudagraphs"),
    )
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument(
        "--schedule",
        default=None,
        choices=("uniform", "power1.5", "power2.0"),
    )
    parser.add_argument("--solver", default=None, choices=("euler", "ab2"))
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("bench_pi05_runtime.py requires CUDA")
    if not args.checkpoint:
        raise SystemExit(
            "provide --checkpoint or set SPARKRT_PI05_CHECKPOINT to a Pi0.5 "
            "pretrained_model directory"
        )
    if not Path(args.checkpoint).exists():
        raise SystemExit(f"checkpoint does not exist: {args.checkpoint}")

    torch.cuda.set_device(torch.device(args.device).index or 0)
    obs = _obs()
    with _pi05_runtime_env(None, None, None, clear=True):
        ref_handle = load_policy_handle(args.checkpoint, device=args.device)
        ref_policy = sparkrt.from_sparkmind_agent(
            ref_handle, backend="eager", device=args.device
        )
        ref_session = ref_policy.session
        torch.manual_seed(20260607)
        noise = _noise(ref_handle, args.device)
        with torch.inference_mode():
            ref_chunk = ref_session.predict_chunk(obs, noise=noise).float()
    del ref_session
    del ref_handle
    gc.collect()
    torch.cuda.empty_cache()

    requested = [part.strip() for part in args.backend.split(",") if part.strip()]
    results = []
    for backend in requested:
        gc.collect()
        torch.cuda.empty_cache()
        with _pi05_runtime_env(args.num_steps, args.schedule, args.solver):
            results.append(
                _benchmark_backend(
                    checkpoint=args.checkpoint,
                    backend=backend,
                    device=args.device,
                    warmup=args.warmup,
                    iters=args.iters,
                    repeats=args.repeats,
                    ref_chunk=ref_chunk,
                    compile_mode=args.compile_mode,
                )
            )

    report = {
        "checkpoint": args.checkpoint,
        "device": args.device,
        "num_steps": args.num_steps,
        "schedule": args.schedule,
        "solver": args.solver or "euler",
        "reference": "default_10_step_eager",
        "warmup": args.warmup,
        "iters": args.iters,
        "repeats": args.repeats,
        "results": results,
    }
    text = json.dumps(report, indent=2)
    print(text, flush=True)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n")


if __name__ == "__main__":
    main()
