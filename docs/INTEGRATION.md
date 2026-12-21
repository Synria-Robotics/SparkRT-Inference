# SparkRT Backend Integration Guide

This document describes how to connect SparkRT to a larger inference backend or
robot service. It focuses on ownership boundaries, process lifecycle,
configuration, concurrency, and failure handling.

## Recommended Ownership Boundary

SparkRT should remain a runtime layer, not an environment or training framework.

| System | Owns |
|--------|------|
| SparkMind2 | Training, checkpoints, model definitions, tokenizers, normalization stats, pre/post-processors, LIBERO envs, task metrics. |
| SparkRT | Inference sessions, action queues, model adapters, runtime presets, execution backend selection, CUDA Graph and TorchCompile acceleration. |
| Backend service | Request routing, robot/task lifecycle, worker management, observability, deployment config, health checks, rollout orchestration. |

The backend should treat SparkRT as a stateful policy engine:

```text
backend worker
  -> load checkpoint once
  -> build RuntimeConfig
  -> create Policy
  -> warm up
  -> reset on task/episode change
  -> step per observation
```

## Integration Modes

### 1. Direct Policy Worker

Use this mode for a robot backend where the service owns observation ingestion
and action dispatch.

```python
import sparkrt
from sparkrt import Observation
from sparkrt.config import RuntimeConfig


class PolicyWorker:
    def __init__(self, checkpoint: str, preset: str = "quality", device: str = "cuda:0"):
        self.config = RuntimeConfig.from_preset(preset, device=device)
        self.policy = sparkrt.load_policy(checkpoint, config=self.config)

    def reset(self) -> None:
        self.policy.reset()

    def step(self, obs: Observation):
        return self.policy.step(obs)
```

Use one `PolicyWorker` per robot stream, task stream, or environment stream.
Do not share a single worker/policy across concurrent tasks.

For ACT deployments that should use temporal ensembling, load with explicit
ACT knobs:

```python
policy = sparkrt.load_policy(
    checkpoint,
    config=RuntimeConfig.from_preset("quality", device="cuda:0"),
    expected_type="act",
    use_temporal_ensemble=True,
    temporal_ensemble_coeff=0.01,
)
```

### 2. SparkMind2 Eval Or Trainer Integration

SparkMind2 evaluation flows already apply policy pre/post-processors. In that
case, do not pass `InferenceSession` directly. Use `PreprocessedRuntimePolicy`:

```python
from sparkrt.config import RuntimeConfig
from sparkrt.eval import PreprocessedRuntimePolicy

policy = PreprocessedRuntimePolicy.from_sparkmind_agent(
    sparkmind_agent_or_handle,
    config=RuntimeConfig.from_preset("quality", device="cuda:0"),
).eval()
```

This wrapper expects policy-preprocessed batches and returns model-space actions.
It prevents double normalization and double action post-processing.

### 3. Dev LIBERO Accuracy Runner

Use the dev runner for backend certification, not production service traffic:

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
    python scripts/eval/run_libero_eval_sparkrt.py \
    --checkpoint /path/to/pretrained_model \
    --preset quality \
    --n-episodes 5 \
    --seed 1000 \
    --output-dir runs/libero_quality_seed1000
```

This script reuses SparkMind2 env creation, observation processors, metrics, and
video handling. SparkRT only supplies the runtime-backed policy.

## Runtime Presets

Use presets to make deployment intent explicit.

| Preset | Use case |
|--------|----------|
| `safe` / `default` | Full-step CUDA Graph path. Use for regression checks and conservative rollouts. |
| `quality` | Full-step TorchCompile path. Use as the recommended compiled inference profile. |
| `latency` | Reduced-step TorchCompile path. Use for latency-sensitive experiments after task-level certification. |
| `memory` | INT8-artifact development profile. Use only with the quantization scripts until artifact loading becomes a public API. |

Recommended backend defaults:

- Start production-like service integration with `quality`.
- Keep `safe` available as a fallback profile.
- Use `latency` only behind a configuration switch or experiment flag.
- Do not use `memory` unless the worker has an explicit INT8 artifact load path.

## Worker Lifecycle

### Startup

1. Select device and preset.
2. Set `TORCHINDUCTOR_CACHE_DIR` for TorchCompile workers.
3. Load the checkpoint once.
4. Construct one `Policy`.
5. Run a warm-up request before accepting traffic.

Example:

```python
from sparkrt.config import RuntimeConfig
import sparkrt

cfg = RuntimeConfig.from_preset("quality", device="cuda:0")
policy = sparkrt.load_policy(checkpoint, config=cfg)
policy.reset()
policy.step(warmup_obs)
```

### Task Or Episode Reset

Call `policy.reset()` when:

- a new natural-language task starts,
- a new episode starts,
- the robot stream changes,
- the previous rollout failed and the action queue must be cleared.

SparkRT policies are stateful because they maintain an action-chunk queue and
per-episode adapter context. Resetting is cheap compared with loading the model.

### Inference

Call `policy.step(obs)` in the control loop. The policy will refill its action
chunk internally when the queue is depleted. For ACT temporal ensembling,
`policy.step(obs)` predicts a fresh chunk each step and returns the online
ensembled current action.

For APIs that need chunk-level output, call `policy.predict_chunk(obs)`
explicitly. Advanced integrations that already have policy-format tensors may
use `policy.session.select_action(...)` / `policy.session.predict_chunk(...)`.
Most robot control loops should use `policy.step(obs)`.

### Shutdown

Release the worker process to release CUDA memory. There is no special shutdown
API required today.

## Concurrency Model

`Policy` and its underlying `InferenceSession` are stateful and should be
treated as single-stream.

Do:

- create one policy per worker process or robot stream,
- pin each worker to one GPU or one MIG slice,
- run independent workers in separate processes,
- keep LIBERO dev eval parallelism modest because MuJoCo and Inductor compile
  workers consume substantial CPU.

Do not:

- share one policy/session across simultaneous tasks,
- call `step` concurrently on the same policy,
- mix multiple prompts or environments into one stateful session unless the
  backend explicitly owns batching and reset boundaries.

## Service API Shape

A minimal service can expose:

```text
POST /load
  checkpoint, preset, device

POST /reset
  task

POST /action
  observation -> action

GET /health
  loaded, preset, device, last_error, warmup_status
```

For lower-latency robot deployments, use an in-process Python worker or gRPC
with shared-memory image transport. Avoid JSON-encoding large images in the
hot path.

## Observability

Record these fields per worker:

- checkpoint path or model version,
- SparkRT git commit,
- SparkMind2 git commit,
- preset name,
- backend kind,
- Pi0.5 `num_steps`, `schedule`, `solver`,
- device,
- Torch/TorchCompile mode,
- Inductor cache directory,
- first prediction latency,
- steady `step` or `predict_chunk` latency,
- CUDA memory after load and after warm-up,
- reset count and task string.

For task-level certification, store `eval_info.json` from the LIBERO runner.

## Failure Handling

Recommended fallback order:

1. Primary configured preset, usually `quality`.
2. `safe` preset if TorchCompile fails or produces unacceptable task behavior.
3. SparkMind2 native agent path for final diagnosis.

TorchCompile-specific notes:

- First compile can take minutes. Warm workers before accepting traffic.
- Pin `TORCHINDUCTOR_CACHE_DIR` to persistent storage.
- Avoid launching many TorchCompile workers at once on the same host; Inductor
  compile worker pools can saturate CPU.

CUDA Graph-specific notes:

- Capture requires stable tensor shapes.
- Shape mismatches fall back to eager execution for that call.
- If deployment uses variable image sizes or prompt shapes, normalize them before
  entering SparkRT or add explicit shape bucketing.

## Recommended Adoption Plan

1. Integrate `quality` preset in a single backend worker.
2. Add warm-up and health checks.
3. Run fixed-batch latency checks on the deployment machine.
4. Run LIBERO or robot-task smoke tests with the same checkpoint and preset.
5. Add `safe` as a runtime fallback.
6. Add `latency` as an experiment flag only after per-task success is acceptable.
7. Later, add native/TensorRT/FP8 backends behind `ExecutionBackend` without
   changing service-level policy APIs.
