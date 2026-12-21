"""Per-region latency profiler for SparkRT sessions.

Attributes a chunk's wall time to the named regions the adapter runs, so we
know *where* the milliseconds go before optimizing. It does this without
touching production code: it wraps each compiled region callable (and the
processor's ``preprocess``) in a CUDA-event timer, runs ``predict_chunk`` a few
times, and prints a per-region breakdown (total ms, calls, ms/call, % of chunk).

Run from the repository root in a CUDA-enabled environment::

    CUDA_VISIBLE_DEVICES=0 \
        python scripts/bench/profile_regions.py [act|pi05|both] \
            --pi05-checkpoint /path/to/pi05/pretrained_model \
            --act-checkpoint /path/to/act/pretrained_model
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sparkrt
from sparkrt.io import load_policy_handle

DEFAULT_PI05_CHECKPOINT = os.environ.get("SPARKRT_PI05_CHECKPOINT")
DEFAULT_ACT_CHECKPOINT = os.environ.get("SPARKRT_ACT_CHECKPOINT")


class _EventTimer:
    """Wrap a callable, recording a CUDA start/end event pair per call.

    Elapsed time is read lazily (after a final ``synchronize``) so the timing
    itself adds no host-side sync into the measured loop.
    """

    def __init__(self, name: str, fn: Callable[..., Any]) -> None:
        self.name = name
        self._fn = fn
        self._events: List[Tuple[Any, Any]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = self._fn(*args, **kwargs)
        end.record()
        self._events.append((start, end))
        return out

    def total_ms(self) -> float:
        return sum(s.elapsed_time(e) for s, e in self._events)

    def calls(self) -> int:
        return len(self._events)

    def reset(self) -> None:
        self._events.clear()


def _instrument(session: sparkrt.InferenceSession) -> Dict[str, _EventTimer]:
    """Wrap every compiled region + the preprocessor in an ``_EventTimer``."""
    timers: Dict[str, _EventTimer] = {}

    compiled = session.adapter._compiled  # noqa: SLF001 - profiling hook
    for name, fn in list(compiled.items()):
        timer = _EventTimer(name, fn)
        compiled[name] = timer
        timers[name] = timer

    pre_fn = session.processor.preprocess
    pre_timer = _EventTimer("preprocess", pre_fn)
    session.processor.preprocess = pre_timer  # type: ignore[method-assign]
    timers["preprocess"] = pre_timer

    return timers


def _reset(timers: Dict[str, _EventTimer]) -> None:
    for t in timers.values():
        t.reset()


def _profile(model: str, ckpt: str, obs: Dict[str, Any], *, warmup: int, iters: int) -> None:
    handle = load_policy_handle(ckpt, device="cuda")
    policy = sparkrt.from_sparkmind_agent(handle, backend="cudagraph")
    session = policy.session
    timers = _instrument(session)

    for _ in range(warmup):
        session.predict_chunk(obs)
    torch.cuda.synchronize()
    _reset(timers)

    # Wall-clock the whole chunk with CUDA events too, for a denominator.
    whole_start = torch.cuda.Event(enable_timing=True)
    whole_end = torch.cuda.Event(enable_timing=True)
    whole_start.record()
    for _ in range(iters):
        session.predict_chunk(obs)
    whole_end.record()
    torch.cuda.synchronize()

    chunk_ms = whole_start.elapsed_time(whole_end) / iters
    rows = sorted(timers.values(), key=lambda t: t.total_ms(), reverse=True)

    print(f"\n[profile] model={model} backend=cudagraph iters={iters}")
    print(f"[profile] {'region':<16}{'ms/chunk':>10}{'calls':>8}{'ms/call':>10}{'% chunk':>9}")
    print(f"[profile] {'-' * 51}")
    attributed = 0.0
    for t in rows:
        per_chunk = t.total_ms() / iters
        calls = t.calls() / iters
        per_call = t.total_ms() / max(1, t.calls())
        pct = 100.0 * per_chunk / chunk_ms if chunk_ms else 0.0
        attributed += per_chunk
        print(
            f"[profile] {t.name:<16}{per_chunk:>10.3f}{calls:>8.1f}"
            f"{per_call:>10.3f}{pct:>8.1f}%"
        )
    other = chunk_ms - attributed
    print(f"[profile] {'-' * 51}")
    print(
        f"[profile] {'python/other':<16}{other:>10.3f}{'':>8}{'':>10}"
        f"{100.0 * other / chunk_ms if chunk_ms else 0.0:>8.1f}%"
    )
    print(f"[profile] {'TOTAL':<16}{chunk_ms:>10.3f}{'':>8}{'':>10}{100.0:>8.1f}%")


def _pi05_obs() -> Dict[str, Any]:
    return {
        "observation.images.image": torch.rand(3, 256, 256, dtype=torch.float32),
        "observation.images.image2": torch.rand(3, 256, 256, dtype=torch.float32),
        "observation.state": torch.randn(8, dtype=torch.float32),
        "task": "pick up the object and place it in the basket",
    }


def _act_obs() -> Dict[str, Any]:
    return {
        "observation.images.top": torch.rand(3, 480, 640, dtype=torch.float32),
        "observation.state": torch.randn(14, dtype=torch.float32),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="both", choices=("act", "pi05", "both"))
    parser.add_argument(
        "--pi05-checkpoint",
        default=DEFAULT_PI05_CHECKPOINT,
        help="SparkMind2 Pi0.5 pretrained_model directory. "
        "Defaults to SPARKRT_PI05_CHECKPOINT when set.",
    )
    parser.add_argument(
        "--act-checkpoint",
        default=DEFAULT_ACT_CHECKPOINT,
        help="SparkMind2 ACT pretrained_model directory. "
        "Defaults to SPARKRT_ACT_CHECKPOINT when set.",
    )
    return parser.parse_args()


def _require_checkpoint(value: str | None, *, model: str, env_var: str) -> str:
    if not value:
        raise SystemExit(
            f"provide --{model}-checkpoint or set {env_var} to a {model} "
            "pretrained_model directory"
        )
    if not Path(value).exists():
        raise SystemExit(f"{model} checkpoint does not exist: {value}")
    return value


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("profiler requires a CUDA GPU")

    if args.model in ("pi05", "both"):
        pi05_checkpoint = _require_checkpoint(
            args.pi05_checkpoint,
            model="pi05",
            env_var="SPARKRT_PI05_CHECKPOINT",
        )
        _profile("pi05", pi05_checkpoint, _pi05_obs(), warmup=5, iters=50)
    if args.model in ("act", "both"):
        act_checkpoint = _require_checkpoint(
            args.act_checkpoint,
            model="act",
            env_var="SPARKRT_ACT_CHECKPOINT",
        )
        _profile("act", act_checkpoint, _act_obs(), warmup=10, iters=100)


if __name__ == "__main__":
    main()
