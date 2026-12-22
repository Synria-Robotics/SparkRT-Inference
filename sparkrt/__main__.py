"""Command-line entry point for SparkRT."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import perf_counter

from sparkrt.alicia_live import MIN_SPEED_MULTIPLIER, limit_motion_speed
from sparkrt.io.checkpoint import (
    _canonical_model_type,
    load_robot_io_from_checkpoint,
    resolve_pretrained_bundle_dir,
)


def _live_backend():
    if sys.platform == "win32":
        from sparkrt.windows_live import WindowsInputs, list_devices

        return WindowsInputs, list_devices
    if sys.platform == "linux":
        from sparkrt.linux_live import LinuxInputs, list_devices

        return LinuxInputs, list_devices
    raise RuntimeError("live hardware input is supported on Windows and Linux")


def checkpoint_info(path: Path) -> tuple[Path, dict]:
    path = path.expanduser()
    if path.is_file():
        if path.name != "model.safetensors":
            raise ValueError("select model.safetensors or the checkpoint directory")
        path = path.parent
    root = resolve_pretrained_bundle_dir(path)
    if not (root / "model.safetensors").is_file() or not (root / "config.json").is_file():
        raise ValueError(f"{root} must contain model.safetensors and config.json from the model export")

    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("checkpoint config.json must contain an object")
    inputs = config.get("input_features") or {}
    camera_prefix = "observation.images."
    return root, {
        "model": _canonical_model_type(config["type"]),
        "cameras": {
            name.removeprefix(camera_prefix): feature["shape"]
            for name, feature in inputs.items()
            if name.startswith(camera_prefix)
        },
        "state_shape": inputs.get("observation.state", {}).get("shape"),
        "robot_io": load_robot_io_from_checkpoint(root),
    }


def main(argv: list[str] | None = None, *, infer_prog: str | None = None) -> None:
    root_parser = argparse.ArgumentParser(prog="python -m sparkrt")
    commands = root_parser.add_subparsers(dest="command", required=True)
    metadata = commands.add_parser("inspect", help="Read the model and input metadata without loading tensors.")
    metadata.add_argument("--checkpoint", type=Path, required=True)
    commands.add_parser("devices", help="List cameras and serial ports on Windows or Linux.")

    parser = commands.add_parser("infer", prog=infer_prog, help="Predict actions from saved images or live inputs.")
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Export directory or its model.safetensors file.",
    )
    parser.add_argument("--model", metavar="TYPE", required=True, help="Model type to run, such as act or pi05.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--images-dir", type=Path, help="Directory with one <camera>.jpg per input camera.")
    source.add_argument("--hardware", type=Path, help="Hardware mapping JSON for this OS (default: ./hardware.json).")
    parser.add_argument(
        "--state", type=float, nargs="*", help="State values for saved images, in checkpoint order and units.",
    )
    parser.add_argument("--instruction", help="Task instruction for Pi0.5.")
    parser.add_argument("--device", help="PyTorch device, such as cpu or cuda:0.")
    parser.add_argument("--execute", action="store_true", help="Send predicted actions to an Alicia-M follower on Windows or Linux.")
    parser.add_argument(
        "--speed", type=float, metavar="FACTOR",
        help=f"Motion speed multiplier for --execute (minimum: {MIN_SPEED_MULTIPLIER:g}, default: 1).",
    )
    parser.add_argument("--once", action="store_true", help="Stop after one live prediction and its execution, if enabled.")
    args = root_parser.parse_args(argv)
    if args.command == "infer" and args.speed is not None:
        if not args.execute:
            parser.error("--speed requires --execute")
        try:
            args.speed = limit_motion_speed(args.speed)
        except ValueError as error:
            parser.error(str(error))

    try:
        if args.command == "devices":
            _, list_devices = _live_backend()
            print(json.dumps(list_devices(), indent=2))
            return

        root, info = checkpoint_info(args.checkpoint)
        if args.command == "inspect":
            print(json.dumps(info, indent=2))
            return

        infer(args, root, info)
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        root_parser.exit(1, f"sparkrt: {error}\n")
    except KeyboardInterrupt:
        root_parser.exit(130)


def infer(args: argparse.Namespace, root: Path, info: dict) -> None:
    from sparkrt import Observation, load_policy

    model = _canonical_model_type(args.model)
    if model != info["model"]:
        raise ValueError(f"--model {args.model} does not match checkpoint type {info['model']}")
    if model == "pi05" and not (args.instruction or "").strip():
        raise ValueError("--instruction is required for Pi0.5")
    if args.execute and args.images_dir is not None:
        raise ValueError("--execute requires live cameras and an Alicia-M follower")
    if args.device and args.device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")

    if args.images_dir is None:
        if args.state is not None:
            raise ValueError("live inference reads measured state. --state is for --images-dir only.")
        inputs_class, _ = _live_backend()
        hardware_path = args.hardware or Path("hardware.json")
        if not hardware_path.is_file():
            raise ValueError(f"hardware mapping not found: {hardware_path}. Create it or pass --hardware.")
        inputs = inputs_class(hardware_path, info)
        print(f"Loading {model} checkpoint...", file=sys.stderr, flush=True)
        load_started = perf_counter()
        with load_policy(str(root), expected_type=model, device=args.device) as policy:
            print(
                f"Model loaded in {perf_counter() - load_started:.2f}s "
                f"(PyTorch device: {policy.metadata.device}). Opening cameras and robot feedback...",
                file=sys.stderr,
                flush=True,
            )
            open_started = perf_counter()
            with ExitStack() as live:
                motion = None
                if args.execute:
                    if policy.action_dim != 7:
                        raise ValueError("--execute requires a seven-value Alicia-M action")
                    observations, motion = live.enter_context(
                        inputs.execution(args.instruction, speed_multiplier=1.0 if args.speed is None else args.speed)
                    )
                else:
                    observations = live.enter_context(inputs.observations(args.instruction))
                print(
                    f"Hardware opened in {perf_counter() - open_started:.2f}s. "
                    "Waiting for the first camera frames and robot state...",
                    file=sys.stderr,
                    flush=True,
                )
                read_started = perf_counter()
                first_observation = next(observations, None)
                if first_observation is None:
                    return
                print(
                    f"First observation received in {perf_counter() - read_started:.2f}s. "
                    "Running the first prediction...",
                    file=sys.stderr,
                    flush=True,
                )
                predict_started = perf_counter()
                actions = policy.predict_chunk(first_observation)
                prediction_elapsed = perf_counter() - predict_started
                print(
                    f"First prediction completed in {prediction_elapsed:.2f}s.",
                    file=sys.stderr,
                    flush=True,
                )
                print_prediction(actions)
                if motion is not None:
                    if args.once:
                        motion.execute_chunk(actions)
                    else:
                        motion.execute_continuously(
                            actions, observations, policy.predict_chunk,
                            execution_steps=policy.n_action_steps,
                            prediction_elapsed=prediction_elapsed,
                        )
                elif not args.once:
                    for observation in observations:
                        print_prediction(policy.predict_chunk(observation))
        return

    if not args.images_dir.is_dir():
        raise ValueError(f"image directory does not exist: {args.images_dir}")
    if args.state is None:
        raise ValueError("--state is required when using --images-dir")

    import cv2
    import numpy as np

    state = np.asarray(args.state, dtype=np.float32)
    if not np.isfinite(state).all():
        raise ValueError("state values must be finite")

    with load_policy(str(root), expected_type=model, device=args.device) as policy:
        if state.size != policy.state_dim:
            raise ValueError(f"expected {policy.state_dim} state values, got {state.size}")

        images = {}
        for camera in policy.camera_names:
            image_path = args.images_dir / f"{camera}.jpg"
            if not image_path.is_file():
                raise ValueError(f"missing camera image: {image_path}")
            image = cv2.imdecode(np.frombuffer(image_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"could not decode camera image: {image_path}")
            images[camera] = image

        observation = Observation(
            images=images,
            state=state,
            instruction=args.instruction,
        )
        print_prediction(policy.predict_chunk(observation))


def print_prediction(actions) -> None:
    print("Action shape:", actions.shape)
    print("First action:", actions[0], flush=True)


if __name__ == "__main__":
    main()
