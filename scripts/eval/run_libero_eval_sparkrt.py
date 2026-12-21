#!/usr/bin/env python
"""Dev-only LIBERO success-rate runner for one SparkRT backend.

Run this inside the SparkMind2 environment. SparkMind2 owns LIBERO env
creation, observation/action processors, and rollout metrics; SparkRT only
provides checkpoint loading plus the runtime backend under evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf, open_dict
from tqdm import trange as _tqdm_trange

import sparkmind.utils.eval_utils as eval_utils
from sparkmind.configs.utils import get_config
from sparkmind.envs.factory import make_env, make_env_pre_post_processors
from sparkmind.envs.utils import close_envs
from sparkmind.utils.random_utils import set_seed
from sparkrt.config import RuntimeConfig
from sparkrt.eval.policy import PreprocessedRuntimePolicy
from sparkrt.io import load_policy_handle


def _quiet_trange(*args: Any, **kwargs: Any):
    kwargs["disable"] = True
    return _tqdm_trange(*args, **kwargs)


eval_utils.trange = _quiet_trange


def _runtime_config_from_args(args: argparse.Namespace) -> RuntimeConfig:
    overrides: dict[str, Any] = {"device": args.device}
    if args.backend is not None:
        overrides["kind"] = args.backend
    if args.num_steps is not None:
        overrides["num_steps"] = args.num_steps
    if args.schedule is not None:
        overrides["schedule"] = args.schedule
    if args.solver is not None:
        overrides["solver"] = args.solver

    if args.preset:
        return RuntimeConfig.from_preset(args.preset, **overrides)

    if "kind" not in overrides:
        overrides["kind"] = "cudagraph"
    return RuntimeConfig.from_preset("default", **overrides)


def _parse_task_ids(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    text = raw.strip().strip("[]")
    if not text:
        return None
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def _build_config(args: argparse.Namespace):
    overrides = [
        f"task={args.task}",
        "train=BaseTaskPi05",
        "inference=true",
        f"device={args.device}",
        f"train.Trainer.pretrained_path={args.checkpoint}",
        f"train.Trainer.inference_kwargs.n_episodes={args.n_episodes}",
        f"train.Trainer.inference_kwargs.batch_size={args.batch_size}",
        f"train.Trainer.inference_kwargs.max_episodes_rendered={args.max_videos}",
    ]
    if args.dataset_root:
        overrides.append(f"task.dataset.root={args.dataset_root}")
    task_ids = _parse_task_ids(args.task_ids)
    if task_ids:
        task_ids_override = ",".join(str(task_id) for task_id in task_ids)
        overrides.append(f"task.env.task_ids=[{task_ids_override}]")

    cfg, _ = get_config(
        config_path="configs",
        config_name="config_vla",
        args=overrides,
        env_name=args.task,
        trainer_name=f"SparkRTAccuracy_{args.backend}",
    )
    if task_ids:
        with open_dict(cfg.task.env):
            cfg.task.env.task_ids = task_ids
            if cfg.task.env.gym_kwargs is None:
                cfg.task.env.gym_kwargs = {}
            OmegaConf.set_struct(cfg.task.env.gym_kwargs, False)
            cfg.task.env.gym_kwargs.task_ids = task_ids
    return cfg


def run(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint does not exist: {checkpoint}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runtime_cfg = _runtime_config_from_args(args)
    args.backend = runtime_cfg.backend.kind
    args.num_steps = runtime_cfg.pi05.num_steps
    args.schedule = runtime_cfg.pi05.schedule
    args.solver = runtime_cfg.pi05.solver

    cfg = _build_config(args)
    set_seed(args.seed, accelerator=None)

    envs = make_env(cfg.task.env, n_envs=int(args.batch_size), use_async_envs=False)
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(cfg.task.env)
    handle = load_policy_handle(str(checkpoint), device=args.device)
    policy = PreprocessedRuntimePolicy.from_sparkmind_agent(
        handle,
        backend=args.backend,
        device=args.device,
        config=runtime_cfg,
    ).eval()

    videos_dir = None
    if args.max_videos > 0:
        videos_dir = output_dir / "videos"
        videos_dir.mkdir(parents=True, exist_ok=True)

    try:
        with torch.no_grad():
            info = eval_utils.eval_policy_all(
                envs=envs,
                policy=policy,
                env_preprocessor=env_preprocessor,
                env_postprocessor=env_postprocessor,
                preprocessor=handle.preprocessor,
                postprocessor=handle.postprocessor,
                n_episodes=int(args.n_episodes),
                videos_dir=videos_dir,
                max_episodes_rendered=int(args.max_videos),
                start_seed=int(args.seed),
                max_parallel_tasks=int(getattr(cfg.task.env, "max_parallel_tasks", 1)),
            )
    finally:
        close_envs(envs)

    info["metadata"] = {
        "backend": args.backend,
        "preset": args.preset or runtime_cfg.preset,
        "checkpoint": str(checkpoint),
        "task": args.task,
        "task_ids": _parse_task_ids(args.task_ids),
        "n_episodes_per_task": int(args.n_episodes),
        "batch_size": int(args.batch_size),
        "seed": int(args.seed),
        "max_videos": int(args.max_videos),
        "num_steps": args.num_steps,
        "schedule": args.schedule,
        "solver": args.solver or "euler",
        "accuracy_runner": True,
        "deterministic_eval_noise": False,
        "task_runtime_isolation": False,
        "torch_dynamo_reset_per_task": False,
    }

    eval_info_path = output_dir / "eval_info.json"
    with eval_info_path.open("w") as fh:
        json.dump(info, fh, indent=2)

    print(
        json.dumps(
            {
                "backend": args.backend,
                "overall": info.get("overall", {}),
                "eval_info": str(eval_info_path),
            },
            indent=2,
        ),
        flush=True,
    )
    return info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="SparkMind2 pretrained_model directory.")
    parser.add_argument(
        "--backend",
        default=None,
        choices=("eager", "cudagraph", "torchcompile"),
        help="SparkRT execution backend. Overrides --preset when both are set.",
    )
    parser.add_argument(
        "--preset",
        default=None,
        help="Optional RuntimeConfig preset: default, safe, latency, quality, memory.",
    )
    parser.add_argument("--device", default="cuda:0", help="Torch device for model/runtime.")
    parser.add_argument("--task", default="Libero/Libero_object", help="SparkMind2 Hydra task group.")
    parser.add_argument("--task-ids", default=None, help="Comma-separated LIBERO task ids, e.g. 7 or 0,7.")
    parser.add_argument("--n-episodes", type=int, default=1, help="Episodes per selected task.")
    parser.add_argument("--batch-size", type=int, default=1, help="Eval env batch size.")
    parser.add_argument("--seed", type=int, default=1000, help="Eval seed passed to SparkMind2 rollout.")
    parser.add_argument("--output-dir", required=True, help="Directory for eval_info.json and videos.")
    parser.add_argument("--dataset-root", default=None, help="Optional SparkMind2 dataset root override.")
    parser.add_argument("--max-videos", type=int, default=0, help="Maximum videos to save per eval run.")
    parser.add_argument("--num-steps", type=int, default=None, help="Override Pi0.5 denoise steps.")
    parser.add_argument(
        "--schedule",
        default=None,
        choices=("uniform", "power1.5", "power2.0"),
        help="Experimental Pi0.5 denoise schedule.",
    )
    parser.add_argument(
        "--solver",
        default=None,
        choices=("euler", "ab2"),
        help="Experimental Pi0.5 solver. Only euler is currently implemented.",
    )
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
