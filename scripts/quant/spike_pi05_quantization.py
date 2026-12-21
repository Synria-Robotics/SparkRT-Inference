#!/usr/bin/env python
"""Dev-only Pi0.5 quantization spike for memory / latency tradeoffs.

This does not modify the runtime backend. It isolates representative MLP stacks
from Pi0.5, quantizes copied modules with torchao, and reports latency, memory,
and output drift against the bf16 eager baseline.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from sparkrt.io import load_policy_handle


DEFAULT_PI05_CHECKPOINT = os.environ.get("SPARKRT_PI05_CHECKPOINT")


class _MLPStack(nn.Module):
    def __init__(self, blocks: list[nn.Module]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = x + block(x)
        return x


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


def _bench(fn: Any, *, warmup: int, iters: int, repeats: int) -> dict[str, Any]:
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1000.0 / iters)
    return {
        "mean": statistics.fmean(samples),
        "stdev": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "samples": samples,
        "iters_per_sample": iters,
    }


def _select_stack(model: Any, scope: str, seq_len: int | None) -> tuple[_MLPStack, int, int]:
    if scope == "expert-mlp":
        expert = model.paligemma_with_expert.gemma_expert.model
        layers = expert.layers
        hidden = int(layers[0].self_attn.q_proj.in_features)
        seq = int(seq_len or model.config.chunk_size)
        return _MLPStack([copy.deepcopy(layer.mlp) for layer in layers]).cuda(), seq, hidden

    if scope == "text-mlp":
        text = model.paligemma_with_expert.paligemma.model.language_model
        layers = text.layers
        hidden = int(layers[0].self_attn.q_proj.in_features)
        seq = int(seq_len or 712)
        return _MLPStack([copy.deepcopy(layer.mlp) for layer in layers]).cuda(), seq, hidden

    if scope == "vision-mlp":
        vision = model.paligemma_with_expert.paligemma.model.vision_tower.vision_model
        layers = vision.encoder.layers
        blocks = []
        for layer in layers:
            if hasattr(layer, "mlp"):
                blocks.append(copy.deepcopy(layer.mlp))
            elif hasattr(layer, "feed_forward"):
                blocks.append(copy.deepcopy(layer.feed_forward))
            else:
                raise ValueError(f"cannot find MLP block on vision layer: {type(layer)}")
        hidden = int(getattr(vision.config, "hidden_size"))
        seq = int(seq_len or 256)
        return _MLPStack(blocks).cuda(), seq, hidden

    raise ValueError("scope must be one of: expert-mlp, text-mlp, vision-mlp")


def _is_big_linear(mod: nn.Module, _: str) -> bool:
    return isinstance(mod, nn.Linear) and min(mod.in_features, mod.out_features) >= 512


def _run_variant(
    name: str,
    module: nn.Module,
    x: torch.Tensor,
    base_out: torch.Tensor,
    *,
    compile_mode: str,
    warmup: int,
    iters: int,
    repeats: int,
) -> dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    mod = module.cuda().eval()
    if name.endswith("+compile"):
        mod = torch.compile(mod, mode=compile_mode)

    with torch.inference_mode():
        out = mod(x).float()
    latency = _bench(lambda: mod(x), warmup=warmup, iters=iters, repeats=repeats)
    memory = _memory()
    mae = (out - base_out).abs().mean().item()
    max_abs = (out - base_out).abs().max().item()
    rel = mae / max(base_out.abs().mean().item(), 1e-12)
    return {
        "name": name,
        "latency_ms": latency,
        "memory": memory,
        "mae_vs_bf16_eager": mae,
        "max_abs_vs_bf16_eager": max_abs,
        "rel_mae_vs_bf16_eager": rel,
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
        "--scope",
        default="expert-mlp",
        choices=("expert-mlp", "text-mlp", "vision-mlp"),
    )
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--input-scale", type=float, default=0.02)
    parser.add_argument("--compile-mode", default="max-autotune")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("spike_pi05_quantization.py requires CUDA")
    if not args.checkpoint:
        raise SystemExit(
            "provide --checkpoint or set SPARKRT_PI05_CHECKPOINT to a Pi0.5 "
            "pretrained_model directory"
        )
    if not Path(args.checkpoint).exists():
        raise SystemExit(f"checkpoint does not exist: {args.checkpoint}")
    torch.cuda.set_device(torch.device(args.device).index or 0)

    handle = load_policy_handle(args.checkpoint, device=args.device)
    model = handle._core_model()
    stack, seq_len, hidden = _select_stack(model, args.scope, args.seq_len)
    dtype = next(stack.parameters()).dtype
    generator = torch.Generator(device=args.device).manual_seed(20260607)
    x = torch.randn(
        1,
        seq_len,
        hidden,
        dtype=dtype,
        device=args.device,
        generator=generator,
    ) * float(args.input_scale)

    with torch.inference_mode():
        base_out = stack(x).float()

    variants = [
        _run_variant(
            "bf16-eager",
            copy.deepcopy(stack),
            x,
            base_out,
            compile_mode=args.compile_mode,
            warmup=args.warmup,
            iters=args.iters,
            repeats=args.repeats,
        ),
        _run_variant(
            "bf16+compile",
            copy.deepcopy(stack),
            x,
            base_out,
            compile_mode=args.compile_mode,
            warmup=args.warmup,
            iters=args.iters,
            repeats=args.repeats,
        ),
    ]

    from torchao.quantization import (
        Int8DynamicActivationInt8WeightConfig,
        Int8WeightOnlyConfig,
        quantize_,
    )

    int8_dynamic = copy.deepcopy(stack)
    quantize_(int8_dynamic, Int8DynamicActivationInt8WeightConfig(), filter_fn=_is_big_linear)
    variants.append(
        _run_variant(
            "int8-dynamic+compile",
            int8_dynamic,
            x,
            base_out,
            compile_mode=args.compile_mode,
            warmup=args.warmup,
            iters=args.iters,
            repeats=args.repeats,
        )
    )

    int8_weight_only = copy.deepcopy(stack)
    quantize_(int8_weight_only, Int8WeightOnlyConfig(), filter_fn=_is_big_linear)
    variants.append(
        _run_variant(
            "int8-weight-only+compile",
            int8_weight_only,
            x,
            base_out,
            compile_mode=args.compile_mode,
            warmup=args.warmup,
            iters=args.iters,
            repeats=args.repeats,
        )
    )

    try:
        from torchao.quantization import Float8WeightOnlyConfig

        fp8_weight_only = copy.deepcopy(stack)
        quantize_(fp8_weight_only, Float8WeightOnlyConfig(), filter_fn=_is_big_linear)
        variants.append(
            _run_variant(
                "fp8-weight-only+compile",
                fp8_weight_only,
                x,
                base_out,
                compile_mode=args.compile_mode,
                warmup=args.warmup,
                iters=args.iters,
                repeats=args.repeats,
            )
        )
    except Exception as exc:  # noqa: BLE001 - spike reports unsupported variants
        variants.append({"name": "fp8-weight-only+compile", "skipped": repr(exc)})

    report = {
        "checkpoint": args.checkpoint,
        "scope": args.scope,
        "seq_len": seq_len,
        "hidden": hidden,
        "dtype": str(dtype),
        "input_scale": float(args.input_scale),
        "compile_mode": args.compile_mode,
        "variants": variants,
    }
    text = json.dumps(report, indent=2)
    print(text, flush=True)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n")


if __name__ == "__main__":
    main()
