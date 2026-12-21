# Python SDK 指南

简体中文 | [English](python_sdk_en.md) | [项目首页](../README.md)

将 SparkRT 接入自己的 Python 程序时，先按[安装指南](installation.md)安装依赖，再准备 [SparkMind2 检查点](inference.md#准备检查点)。

## 基本用法

### 1. 加载策略

可以直接加载 SparkMind2 的 `pretrained_model` 检查点。

```python
import sparkrt

policy = sparkrt.load_policy(
    "/path/to/checkpoints/020000/pretrained_model",
    expected_type="pi05",   # optional guard against loading the wrong artifact
    preset="latency",      # optional; no preset/config defaults to eager
)
```

也可以接入已经由 SparkMind2 构建好的 agent。

```python
import sparkrt
from sparkrt.config import RuntimeConfig

policy = sparkrt.from_sparkmind_agent(agent, config=RuntimeConfig.from_preset("quality"))
```

两个函数都返回 `Policy`。构造观测之前，先查看策略的输入要求。

```python
policy.camera_names          # e.g. ("image", "image2")  or  ("top",)
policy.state_dim             # length of the state vector (0 if unused)
policy.requires_instruction  # True for Pi0.5, False for ACT
policy.action_dim            # environment action dimensionality
policy.metadata              # checkpoint/backend/device/robot_io metadata
```

### 2. 构造观测

`policy.step(obs)` 接收一个时间步的 `Observation`。调用方提供原始相机帧、机器人状态及相机名称。SparkRT 负责通道顺序、数据类型、归一化、批次维度和分词。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `images` | `dict[str, ndarray]` | 键名使用 `policy.camera_names`。每帧使用 NumPy 数组或 PyTorch 张量，采用 **HWC BGR**，支持 `uint8` 的 `[0,255]` 或浮点数的 `[0,1]`。也接受 CHW。单相机策略可以直接传入一张图像。 |
| `state` | 一维数组 | 长度为 `policy.state_dim`。按照检查点要求排列特征并使用对应单位，SparkRT 会应用检查点的归一化。 |
| `instruction` | `str` 或 `None` | `policy.requires_instruction` 为真时必填，对应 Pi0.5。ACT 会忽略该字段。 |

图像帧使用 BGR 且不带批次维度，与 OpenCV 的默认通道顺序一致。SparkRT 将 BGR 转为 RGB、HWC 转为 CHW，把 `uint8` 缩放到 `[0,1]`，再交由检查点的预处理器添加批次维度。

### 3. 执行一个推理步骤

#### ACT 示例（图像和状态）

此示例使用一个相机和 14 维状态向量的 ACT 检查点。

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

ACT 的时间集成与 LeRobot 和 SparkMind2 的在线更新方式一致。每次调用 `policy.step(obs)` 都会预测新的动作块，并返回集成后的当前动作。当应用自己管理动作块的执行，或要做动作块级的一致性检查时，使用 `policy.predict_chunk(obs)`。

#### Pi0.5 示例（多相机、状态和指令）

此示例使用两个相机、8 维状态向量和一条任务指令的 Pi0.5 检查点。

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

由应用管理动作队列时，调用 `policy.predict_chunk(obs)`。它返回完成后处理的 NumPy 动作块，用于环境控制。若高级一致性检查或后端基准需要模型空间的原始张量，直接调用 `policy.session.predict_chunk(policy_obs)`。

### 4. 管理策略生命周期

使用上下文管理器在任务完成后关闭策略。开始一轮新任务时调用 `policy.reset()`。对于长期运行的服务，可以在加载后预热一次。

```python
with sparkrt.load_policy("/path/to/pretrained_model", preset="quality") as policy:
    policy.warmup(first_obs)  # runs one chunk prediction, then resets queues
    action = policy.step(first_obs)
```

## 运行时预设

内置预设位于 [sparkrt/config/presets](../sparkrt/config/presets)，可作为部署配置重复使用。调用 `sparkrt.load_policy(..., config=None)` 默认使用 eager 后端，`RuntimeConfig()` 也是如此。启用预设需要明确选择预设名称，并安装 `sparkrt[presets]` 或 `omegaconf`。

安装预设扩展以加载内置 YAML 配置。例如，可以在 CPU 环境中安装 `.[presets]`，也可以在安装硬件支持时合用 `.[windows,presets]` 或 `.[linux,presets]`。

```bash
python -m pip install -e ".[presets]" -r requirements/torch-cpu.txt
```

CUDA 环境在同一条命令中使用 `requirements/torch-cu128.txt`。

| 预设 | 用途 |
| --- | --- |
| `default` 或 `safe` | 使用 CUDA Graph 和 Pi0.5 的 10 步均匀调度。如何与 eager 模式对比请参阅[基准测试指南](BENCHMARKS.md)。 |
| `quality` | 使用 TorchCompile 和 Pi0.5 的 10 步均匀调度，适合在完整步数下使用编译加速。 |
| `latency` | 使用 TorchCompile 并减少 Pi0.5 去噪步数，适合优先降低单流延迟的场景。 |
| `memory` | INT8 权重的实验配置。当前用量化脚本加载权重，公开的 `load_policy` 接口负责常规检查点。 |

一般可先选择预设。需要逐项调整的部署可以直接构造 `RuntimeConfig`。

```python
from sparkrt.config import RuntimeConfig

cfg = RuntimeConfig.from_preset("quality", kind="torchcompile")
cfg = RuntimeConfig.from_preset("latency", num_steps=8)
```

不使用 YAML 的部署也可以在代码中配置。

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

## 后端集成

建议的服务流程如下。

1. 每个 worker 进程及机器人或环境数据流使用自己的 SparkRT `Policy`。
2. worker 启动时预热策略，尤其是在使用 TorchCompile 时。
3. 切换任务或开始新一轮任务时，调用 `policy.reset()`。
4. 在控制循环中调用 `policy.step(obs)`。
5. 为并发任务分别维护策略状态。

如果 SparkMind2 的评测流程已经执行策略的前后处理，使用 `sparkrt.eval.PreprocessedRuntimePolicy` 接入，让归一化和动作后处理各执行一次。

完整的集成方案、生命周期、并发模型和故障处理见 [INTEGRATION.md](INTEGRATION.md)。

## 架构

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

| 层 | Python 包 | 职责 |
| --- | --- | --- |
| 处理器 | `sparkrt.processors` | 将观测转换成模型输入批次，并把模型动作转换为环境动作。 |
| 适配器 | `sparkrt.adapters` | 用有名称的固定形状 `Region` 描述模型计算，组织 Pi0.5 去噪等模型专用流程。 |
| 后端 | `sparkrt.backends` | 使用 PyTorch eager、CUDA Graph 回放或 TorchCompile 执行计算区域。 |
| 会话 | `sparkrt.session` | 管理运行时状态、动作块队列、重置行为和模型无关的动作循环。 |
| 配置 | `sparkrt.config` | 提供不可变的数据类配置和可选的 YAML 预设。 |

`sparkrt.core` 的核心接口可以独立导入，便于在不加载 SparkMind2 或 PyTorch 的环境里使用。
