# Python SDK

[简体中文](python_sdk.md) | English | [Project home](../README_EN.md)

To integrate SparkRT into your Python application, follow the [installation guide](installation_en.md) and prepare a [SparkMind2 checkpoint](inference_en.md#prepare-a-checkpoint).

## Basic Usage

### 1. Load a policy

Load a SparkMind2 `pretrained_model` checkpoint directly.

```python
import sparkrt

policy = sparkrt.load_policy(
    "/path/to/checkpoints/020000/pretrained_model",
    expected_type="pi05",   # optional guard against loading the wrong artifact
    preset="latency",      # optional; no preset/config defaults to eager
)
```

You can also wrap an agent that SparkMind2 has already constructed.

```python
import sparkrt
from sparkrt.config import RuntimeConfig

policy = sparkrt.from_sparkmind_agent(agent, config=RuntimeConfig.from_preset("quality"))
```

Both functions return a `Policy`. Inspect its input requirements before
building observations.

```python
policy.camera_names          # e.g. ("image", "image2")  or  ("top",)
policy.state_dim             # length of the state vector (0 if unused)
policy.requires_instruction  # True for Pi0.5, False for ACT
policy.action_dim            # environment action dimensionality
policy.metadata              # checkpoint/backend/device/robot_io metadata
```

### 2. Build an observation

`policy.step(obs)` takes an `Observation` describing one timestep. You supply raw
camera frames and the robot state with **friendly camera names**; SparkRT handles
the channel-order, dtype, normalization, batching, and tokenization internally.

| Field | Type | Notes |
|-------|------|-------|
| `images` | `dict[str, ndarray]` | Keyed by `policy.camera_names`. Each frame: NumPy (or torch) **HWC BGR**, `uint8` `[0,255]` or float `[0,1]`. CHW is also accepted. A single-camera policy may take a bare array. |
| `state` | 1-D array | Length `policy.state_dim`. Use the checkpoint's feature order and units. SparkRT applies the checkpoint's normalization. |
| `instruction` | `str` or `None` | Required when `policy.requires_instruction` is `True` (Pi0.5). Ignored by ACT. |

Image frames are BGR with no batch dimension, matching OpenCV.
SparkRT converts BGR to RGB and HWC to CHW, then scales `uint8` values to
`[0, 1]`. The checkpoint preprocessor handles batching.

### 3. Run an inference step

#### ACT example (images + state)

This example uses an ACT checkpoint with one camera and a 14-value state vector.

```python
import sparkrt
from sparkrt import Observation

policy = sparkrt.load_policy(
    "/path/to/act/checkpoints/200000/pretrained_model",
    expected_type="act",
    use_temporal_ensemble=True,
    temporal_ensemble_coeff=0.01,
)
# policy.camera_names == ("top",); policy.state_dim == 14; requires_instruction == False

policy.reset()  # at the start of each episode
for _ in range(horizon):
    obs = Observation(
        images={"top": camera_bgr},          # (480, 640, 3) uint8 HWC BGR
        state=joint_positions,               # shape (14,) float
    )
    action = policy.step(obs)                # numpy action, shape (action_dim,)
    robot.apply(action)
```

ACT temporal ensembling matches the LeRobot/SparkMind2 online update: each
`policy.step(obs)` predicts a fresh chunk and returns the ensembled current
action. Use `policy.predict_chunk(obs)` only when the host intentionally manages
chunk execution or runs chunk-level parity checks.

#### Pi0.5 example (multi-camera + state + instruction)

This example uses a Pi0.5 checkpoint with two cameras, an eight-value state
vector, and a task instruction.

```python
import sparkrt
from sparkrt import Observation

policy = sparkrt.load_policy(
    "/path/to/pi05/checkpoints/020000/pretrained_model",
    expected_type="pi05",
    preset="latency",
)
# policy.camera_names == ("image", "image2"); policy.state_dim == 8; requires_instruction == True

policy.reset()
for _ in range(horizon):
    obs = Observation(
        images={
            "image": base_bgr,    # (256, 256, 3) uint8 HWC BGR
            "image2": wrist_bgr,  # (256, 256, 3) uint8 HWC BGR
        },
        state=robot_state,        # shape (8,) float
        instruction="pick up the object and place it in the basket",
    )
    action = policy.step(obs)
    robot.apply(action)
```

For host-managed action queues, call `policy.predict_chunk(obs)`. It returns a
postprocessed environment-space numpy action chunk. For advanced parity checks
or backend benchmarks that need raw model-space tensors, call
`policy.session.predict_chunk(policy_obs)` directly.

### 4. Manage policy lifetime

Use the context manager to close the policy when finished. Call
`policy.reset()` at the start of a new episode. In a long-running service,
warm up the policy once after loading it.

```python
with sparkrt.load_policy("/path/to/pretrained_model", preset="quality") as policy:
    policy.warmup(first_obs)  # runs one chunk prediction, then resets queues
    action = policy.step(first_obs)
```

## Runtime Presets

Built-in presets live under [sparkrt/config/presets](../sparkrt/config/presets).
They are intended as named deployment profiles rather than one-off benchmark
commands. Calling `sparkrt.load_policy(..., config=None)` uses the eager backend;
`RuntimeConfig()` has the same dependency-light eager default. Presets are
explicit opt-in profiles and require `sparkrt[presets]` / `omegaconf`.

Install the preset extra to load the built-in YAML profiles. For example, add
it to the CPU installation with `.[presets]`, or combine extras as
`.[windows,presets]` or `.[linux,presets]` when installing hardware support.

```bash
python -m pip install -e ".[presets]" -r requirements/torch-cpu.txt
```

For a CUDA environment, use `requirements/torch-cu128.txt` in the same command.

| Preset | Purpose |
|--------|---------|
| `default` / `safe` | CUDA Graph path with a 10-step uniform Pi0.5 schedule. See the [benchmark guide](BENCHMARKS.md) to compare against eager execution. |
| `quality` | TorchCompile path with a 10-step uniform Pi0.5 schedule. Use when you want compile acceleration at the full step count. |
| `latency` | Aggressive TorchCompile path with fewer Pi0.5 denoise steps. Use when lowest single-stream latency is more important than strict task-level stability. |
| `memory` | Development profile for the INT8-artifact memory path. Artifact loading is currently handled by the quantization scripts, not the public `load_policy` API. |

Most users should choose a preset instead of overriding individual fields. For
advanced deployments, construct `RuntimeConfig` directly:

```python
from sparkrt.config import RuntimeConfig

cfg = RuntimeConfig.from_preset("quality", kind="torchcompile")
cfg = RuntimeConfig.from_preset("latency", num_steps=8)
```

Programmatic configuration is also available for deployments that should not
load YAML:

```python
from sparkrt.config import (
    ActRuntimeConfig,
    BackendConfig,
    Pi05RuntimeConfig,
    RuntimeConfig,
)

cfg = RuntimeConfig(
    backend=BackendConfig(kind="torchcompile"),
    act=ActRuntimeConfig(temporal_ensemble_coeff=0.01),
    pi05=Pi05RuntimeConfig(num_steps=10, schedule="uniform"),
    device="cuda:0",
)
```

## Backend Integration

Recommended service shape:

1. Load one SparkRT `Policy` per worker process and robot/environment stream.
2. Warm the policy during worker startup, especially for TorchCompile.
3. Call `policy.reset()` when the task changes or a new episode starts.
4. Call `policy.step(obs)` from the control loop.
5. Do not share a single stateful policy across concurrent tasks.

For SparkMind2 eval flows that already run the policy pre/post-processors, use
`sparkrt.eval.PreprocessedRuntimePolicy` rather than passing a `Policy` /
`InferenceSession` directly. This avoids applying normalization and action
post-processing twice.

See [INTEGRATION.md](INTEGRATION.md) for the full integration plan,
lifecycle recommendations, concurrency model, and failure handling.

## Architecture

```text
Observation (friendly camera names)
  -> Policy (SDK surface: step / reset / discovery)
  -> InferenceSession (stateful action queue / reset semantics)
  -> SparkMind processor (normalize / tokenize)
  -> model adapter (model orchestration, including Pi0.5 denoising)
  -> backend-compiled Regions (eager / CUDA Graph / TorchCompile)
  -> SparkMind processor (action postprocess)
  -> action
```

| Layer | Package | Responsibility |
|-------|---------|----------------|
| Processors | `sparkrt.processors` | Convert observations to model-ready batches and convert model actions back to environment actions. |
| Adapters | `sparkrt.adapters` | Describe model computation as named fixed-shape `Region`s and own model-specific orchestration such as the Pi0.5 denoise loop. |
| Backends | `sparkrt.backends` | Execute regions with eager PyTorch, CUDA Graph replay, or TorchCompile. |
| Session | `sparkrt.session` | Own runtime state, action-chunk queues, reset semantics, and the model-agnostic action loop. |
| Config | `sparkrt.config` | Provide frozen dataclass configuration plus optional YAML presets. |

The core contracts in `sparkrt.core` are intentionally lightweight and import
without SparkMind2 or torch.
