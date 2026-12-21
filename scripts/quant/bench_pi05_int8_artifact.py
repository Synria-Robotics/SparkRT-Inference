#!/usr/bin/env python
"""Dev-only Pi0.5 INT8 artifact direct-load benchmark."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import os
import resource
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

import sparkrt
from export_pi05_int8_artifact import select_pi05_linear_modules
from sparkrt.io.checkpoint import (
    PolicyHandle,
    _attach_pi05_helpers,
    _attach_pi05_reference,
    _build_cfg,
    _is_visual,
    _load_processors,
    load_policy_handle,
)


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


def _cpu_memory() -> dict[str, float | int | None]:
    rss_kb = None
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                    break
    except OSError:
        pass
    maxrss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "rss_gb": round(rss_kb / (1024**2), 4) if rss_kb is not None else None,
        "maxrss_gb": round(maxrss_kb / (1024**2), 4),
    }


def _obs() -> dict[str, Any]:
    return {
        "observation.images.image": torch.rand(
            3,
            256,
            256,
            dtype=torch.float32,
            generator=torch.Generator(device="cpu").manual_seed(20260607),
        ),
        "observation.images.image2": torch.rand(
            3,
            256,
            256,
            dtype=torch.float32,
            generator=torch.Generator(device="cpu").manual_seed(20260608),
        ),
        "observation.state": torch.randn(
            8,
            dtype=torch.float32,
            generator=torch.Generator(device="cpu").manual_seed(20260609),
        ),
        "task": "pick up the object and place it in the basket",
    }


def _noise(handle: Any, device: str) -> Any:
    model = handle._core_model()
    torch.manual_seed(20260607)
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


def _direct_load_handle(args: argparse.Namespace) -> tuple[PolicyHandle, dict[str, Any]]:
    from sparkmind.learning.VLA.models.pi05_model import PI05Pytorch
    from sparkmind.learning.VLA.models.pi_utils.init_utils import materialize_pi_runtime_buffers
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    cfg = _build_cfg(args.checkpoint)
    with torch.device("meta"):
        model = PI05Pytorch(cfg.Model, rtc_processor=None)
    selected = select_pi05_linear_modules(model, args.target)
    selected_set = set(selected)
    quantize_(
        model,
        Int8WeightOnlyConfig(),
        filter_fn=lambda module, name: isinstance(module, nn.Linear) and name in selected_set,
    )
    after_meta_quant = _memory()
    cpu_after_meta_quant = _cpu_memory()

    load_kwargs: dict[str, Any] = {
        "map_location": args.device if args.load_mode == "cuda" else "cpu",
        "weights_only": False,
    }
    if args.load_mode == "cpu-mmap":
        load_kwargs["mmap"] = True
    state_dict = torch.load(args.artifact, **load_kwargs)
    after_torch_load = _memory()
    cpu_after_torch_load = _cpu_memory()
    missing, unexpected = model.load_state_dict(state_dict, strict=True, assign=True)
    after_assign = _memory()
    cpu_after_assign = _cpu_memory()
    del state_dict
    gc.collect()
    torch.cuda.empty_cache()
    after_del_state = _memory()
    cpu_after_del_state = _cpu_memory()

    if args.load_mode != "cuda":
        materialize_pi_runtime_buffers(model, "cpu")
        after_runtime_buffers_cpu = _memory()
        cpu_after_runtime_buffers_cpu = _cpu_memory()
        model.to(args.device)
    else:
        after_runtime_buffers_cpu = None
        cpu_after_runtime_buffers_cpu = None
    after_model_to_device = _memory()
    cpu_after_model_to_device = _cpu_memory()

    if args.load_mode == "cuda":
        materialize_pi_runtime_buffers(model, args.device)
    model.eval()
    after_runtime_buffers = _memory()
    cpu_after_runtime_buffers = _cpu_memory()

    preprocessor, postprocessor = _load_processors(args.checkpoint, args.device)
    image_features = [
        key for key, feature in (cfg.Model.input_features or {}).items() if _is_visual(feature)
    ]
    handle = PolicyHandle(
        model=model,
        cfg=cfg,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        image_features=image_features,
        device=args.device,
    )
    _attach_pi05_helpers(handle)
    _attach_pi05_reference(handle)
    memory = {
        "after_meta_quant": after_meta_quant,
        "after_torch_load": after_torch_load,
        "after_assign": after_assign,
        "after_del_state": after_del_state,
        "after_runtime_buffers_cpu": after_runtime_buffers_cpu,
        "after_model_to_device": after_model_to_device,
        "after_runtime_buffers": after_runtime_buffers,
        "cpu_after_meta_quant": cpu_after_meta_quant,
        "cpu_after_torch_load": cpu_after_torch_load,
        "cpu_after_assign": cpu_after_assign,
        "cpu_after_del_state": cpu_after_del_state,
        "cpu_after_runtime_buffers_cpu": cpu_after_runtime_buffers_cpu,
        "cpu_after_model_to_device": cpu_after_model_to_device,
        "cpu_after_runtime_buffers": cpu_after_runtime_buffers,
        "missing": list(missing),
        "unexpected": list(unexpected),
    }
    return handle, memory


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.compile_mode:
        os.environ["SPARKRT_COMPILE_MODE"] = args.compile_mode

    torch.cuda.set_device(torch.device(args.device).index or 0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    obs = _obs()
    load_start = time.perf_counter()
    with _pi05_runtime_env(args.num_steps, args.schedule, args.solver):
        handle, load_memory = _direct_load_handle(args)
    load_s = time.perf_counter() - load_start
    with _pi05_runtime_env(args.num_steps, args.schedule, args.solver):
        policy = sparkrt.from_sparkmind_agent(
            handle, backend=args.backend, device=args.device
        )
        session = policy.session
        noise = _noise(handle, args.device)

        try:
            with torch.inference_mode():
                first_start = time.perf_counter()
                out = session.predict_chunk(obs, noise=noise).float()
                torch.cuda.synchronize()
                first_predict_s = time.perf_counter() - first_start

                for _ in range(args.warmup):
                    session.predict_chunk(obs, noise=noise)
                torch.cuda.synchronize()
                after_warmup = _memory()

            samples = []
            torch.cuda.reset_peak_memory_stats()
            for _ in range(args.repeats):
                samples.append(_measure(session, obs, noise, iters=args.iters))
            steady_memory = _memory()
            backend_error = None
        except Exception as exc:  # noqa: BLE001 - benchmark reports backend failures
            out = None
            first_predict_s = None
            after_warmup = None
            samples = []
            steady_memory = _memory()
            backend_error = repr(exc)

    with _pi05_runtime_env(None, None, None, clear=True):
        ref_handle = load_policy_handle(args.checkpoint, device=args.device)
        ref_policy = sparkrt.from_sparkmind_agent(
            ref_handle, backend="eager", device=args.device
        )
        ref_session = ref_policy.session
        with torch.inference_mode():
            ref = ref_session.predict_chunk(obs, noise=noise).float()

    if out is not None:
        mae = (out - ref).abs().mean().item()
        max_abs = (out - ref).abs().max().item()
        rel_mae = mae / max(ref.abs().mean().item(), 1e-12)
    else:
        mae = max_abs = rel_mae = None

    report = {
        "checkpoint": args.checkpoint,
        "artifact": args.artifact,
        "target": args.target,
        "backend": args.backend,
        "compile_mode": args.compile_mode if args.backend == "torchcompile" else None,
        "load_mode": args.load_mode,
        "num_steps": args.num_steps,
        "schedule": args.schedule,
        "solver": args.solver or "euler",
        "reference": "default_10_step_bf16_eager",
        "load_s": round(load_s, 3),
        "first_predict_s": round(first_predict_s, 3) if first_predict_s is not None else None,
        "backend_error": backend_error,
        "mae_vs_bf16_eager": mae,
        "max_abs_vs_bf16_eager": max_abs,
        "rel_mae_vs_bf16_eager": rel_mae,
        "latency_ms_per_chunk": {
            "mean": statistics.fmean(samples) if samples else None,
            "stdev": statistics.stdev(samples) if len(samples) > 1 else 0.0,
            "samples": samples,
            "iters_per_sample": args.iters,
        },
        "memory_direct_load": load_memory,
        "memory_after_warmup": after_warmup,
        "memory_steady": steady_memory,
    }
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_PI05_CHECKPOINT,
        help="SparkMind2 Pi0.5 pretrained_model directory. "
        "Defaults to SPARKRT_PI05_CHECKPOINT when set.",
    )
    parser.add_argument("--artifact", required=True)
    parser.add_argument(
        "--target",
        default="paligemma_language_linear",
        choices=(
            "all_linear",
            "paligemma_language_attn",
            "paligemma_language_linear",
            "paligemma_language_mlp",
            "paligemma_language_mlp_plus_vision_mlp",
            "selected_linear",
        ),
    )
    parser.add_argument(
        "--backend",
        default="cudagraph",
        choices=("eager", "cudagraph", "torchcompile"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--load-mode",
        default="cuda",
        choices=("cuda", "cpu", "cpu-mmap"),
        help=(
            "Artifact load strategy: cuda maps tensors directly to GPU; "
            "cpu/cpu-mmap load on CPU first, assign into the meta skeleton, "
            "then move the model to the target device."
        ),
    )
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
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("bench_pi05_int8_artifact.py requires CUDA")
    args = parse_args()
    if not args.checkpoint:
        raise SystemExit(
            "provide --checkpoint or set SPARKRT_PI05_CHECKPOINT to a Pi0.5 "
            "pretrained_model directory"
        )
    benchmark(args)


if __name__ == "__main__":
    main()
