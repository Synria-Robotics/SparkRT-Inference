#!/usr/bin/env python
"""Dev-only Pi0.5 INT8 weight-only artifact exporter.

This is an experiment tool, not a runtime API. It loads a bf16 Pi0.5
``pretrained_model`` checkpoint, applies torchao INT8 weight-only quantization to
selected Linear modules, and saves a ``torch.save`` state_dict artifact that can
be loaded into a meta-constructed quantized skeleton.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from sparkrt.io import load_policy_handle


DEFAULT_PI05_CHECKPOINT = os.environ.get("SPARKRT_PI05_CHECKPOINT")


_EXCLUDE_SUBSTRINGS = (
    "vision_tower",
    "multi_modal_projector",
    "input_layernorm",
    "post_attention_layernorm",
    "model.norm",
    "embed_tokens",
    "embed_positions",
)

_TARGET_INCLUDE_SUBSTRINGS = {
    "all_linear": ("",),
    "paligemma_language_attn": (
        "paligemma_with_expert.paligemma.model.language_model.layers",
    ),
    "selected_linear": (
        "paligemma_with_expert.paligemma.model.language_model.layers",
        "paligemma_with_expert.paligemma.language_model.layers",
        "paligemma_with_expert.gemma_expert.model.layers",
        "action_in_proj",
        "action_out_proj",
        "time_mlp_in",
        "time_mlp_out",
    ),
    "paligemma_language_linear": (
        "paligemma_with_expert.paligemma.model.language_model.layers",
        "paligemma_with_expert.paligemma.language_model.layers",
    ),
    "paligemma_language_mlp": (
        "paligemma_with_expert.paligemma.model.language_model.layers",
    ),
    "paligemma_language_mlp_plus_vision_mlp": (
        "paligemma_with_expert.paligemma.model.language_model.layers",
        "paligemma_with_expert.paligemma.model.vision_tower.encoder.layers",
    ),
}

_TARGET_ARTIFACT_NAMES = {
    "all_linear": "model_int8_all_linear_state.pt",
    "paligemma_language_attn": "model_int8_pali_lang_attn_state.pt",
    "selected_linear": "model_int8_selected_linear.pt",
    "paligemma_language_linear": "model_int8_pali_lang_state.pt",
    "paligemma_language_mlp": "model_int8_pali_lang_mlp_state.pt",
    "paligemma_language_mlp_plus_vision_mlp": "model_int8_pali_lang_mlp_vision_mlp_state.pt",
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


def select_pi05_linear_modules(model: nn.Module, target: str) -> list[str]:
    include_substrings = _TARGET_INCLUDE_SUBSTRINGS[target]
    selected: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if target == "all_linear":
            selected.append(name)
            continue
        if target == "paligemma_language_attn":
            if (
                any(part in name for part in include_substrings)
                and ".self_attn." in name
            ):
                selected.append(name)
            continue
        if target == "paligemma_language_mlp":
            if any(part in name for part in include_substrings) and ".mlp." in name:
                selected.append(name)
            continue
        if target == "paligemma_language_mlp_plus_vision_mlp":
            is_language_mlp = (
                "paligemma_with_expert.paligemma.model.language_model.layers" in name
                and ".mlp." in name
            )
            is_vision_mlp = (
                "paligemma_with_expert.paligemma.model.vision_tower.encoder.layers" in name
                and ".mlp." in name
            )
            if is_language_mlp or is_vision_mlp:
                selected.append(name)
            continue
        if any(part in name for part in _EXCLUDE_SUBSTRINGS):
            continue
        if any(part in name for part in include_substrings):
            selected.append(name)
    return selected


def export(args: argparse.Namespace) -> dict[str, Any]:
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    if not args.checkpoint:
        raise SystemExit(
            "provide --checkpoint or set SPARKRT_PI05_CHECKPOINT to a Pi0.5 "
            "pretrained_model directory"
        )
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint does not exist: {checkpoint}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.cuda.set_device(torch.device(args.device).index or 0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    handle = load_policy_handle(str(checkpoint), device=args.device)
    model = handle._core_model()
    after_bf16_load = _memory()

    selected = select_pi05_linear_modules(model, args.target)
    if not selected:
        raise SystemExit(f"no Pi0.5 Linear modules selected for target={args.target!r}")
    modules = dict(model.named_modules())
    selected_set = set(selected)
    selected_weight_bytes_before = sum(
        int(modules[name].weight.numel() * modules[name].weight.element_size())
        for name in selected
    )
    estimated_int8_weight_bytes = sum(int(modules[name].weight.numel()) for name in selected)

    quantize_(
        model,
        Int8WeightOnlyConfig(),
        filter_fn=lambda module, name: isinstance(module, nn.Linear) and name in selected_set,
    )
    after_quantize = _memory()

    artifact_path = output_dir / _TARGET_ARTIFACT_NAMES[args.target]
    torch.save(model.state_dict(), artifact_path)

    report = {
        "source_checkpoint": str(checkpoint),
        "target": args.target,
        "artifact": str(artifact_path),
        "artifact_size_gb": _gb(artifact_path.stat().st_size),
        "export_s": round(time.perf_counter() - start, 3),
        "selected_linear_modules": len(selected),
        "selected_weight_bytes_before": selected_weight_bytes_before,
        "estimated_int8_weight_bytes": estimated_int8_weight_bytes,
        "selected_weight_gb_before": _gb(selected_weight_bytes_before),
        "estimated_int8_weight_gb": _gb(estimated_int8_weight_bytes),
        "memory_after_bf16_load": after_bf16_load,
        "memory_after_quantize": after_quantize,
        "selected_module_names": selected,
    }
    report_path = output_dir / "metadata.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "selected_module_names"}, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_PI05_CHECKPOINT,
        help="SparkMind2 Pi0.5 pretrained_model directory. "
        "Defaults to SPARKRT_PI05_CHECKPOINT when set.",
    )
    parser.add_argument(
        "--target",
        default="paligemma_language_linear",
        choices=tuple(_TARGET_INCLUDE_SUBSTRINGS),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("export_pi05_int8_artifact.py requires CUDA")
    export(parse_args())


if __name__ == "__main__":
    main()
