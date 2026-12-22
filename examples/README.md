# 离线推理示例

[English](#english)

按[安装指南](../docs/installation.md)选择「离线推理或 Python SDK」的 CPU 或 CUDA 版本。安装完成后，在仓库根目录运行以下任一命令。无需联网、下载权重、准备分词器或连接设备。

```bash
python examples/demo_act.py
python examples/demo_pi05.py
```

两个示例会在内存中生成 64 × 64 的移动色块画面和 7 个模拟状态值。每帧调用一次 SparkRT 的 `predict_chunk`，不会连接机械臂或下发动作。

| 示例 | 实际运行的计算 |
| --- | --- |
| ACT | 随机初始化的 ResNet-18 处理图像，精简的 ACT 编码器和解码器结合状态预测动作。 |
| π0.5 | 缩小的视觉和语言网络处理图像、指令与状态，动作专家执行 3 步去噪。使用本地 UTF-8 字节和量化状态编码，替代正式模型的分词器。 |

默认优先使用 CUDA，无法使用 CUDA 时自动选择 CPU。脚本预热一次后预测 10 帧。可指定设备、帧数和 π0.5 的任务指令。

```bash
python examples/demo_act.py --device cpu --frames 30
python examples/demo_pi05.py --device cuda --frames 30 --instruction "Move the orange block"
```

每帧都按正式推理的格式打印 `Action shape` 和 `First action`。ACT 示例每次预测 100 步，输出 `(100, 7)`。π0.5 示例每次预测 50 步，输出 `(50, 7)`。每步包含 7 个数值，终端只展示第一步。`--frames` 控制预测次数，不改变每次预测的步数。

示例在内存中创建模型配置，无需读取权重目录。使用训练好的模型时，SparkRT 从模型目录的 `config.json` 读取 `chunk_size`（预测步数）和 `output_features.action.shape[0]`（每步数值个数）。不同模型的输出形状可能不同。

所有帧的形状正确且数值有限时，脚本打印 `PASS`、平均推理耗时和每秒预测帧数。设备信息和测试摘要写入标准错误流，标准输出只包含预测结果。

**这些示例使用随机权重。** 输出没有实际控制意义，请勿发送给机械臂。结果仅验证简化网络和推理流程，无法验证训练模型的精度、显存需求、速度或抓取效果。要测试自己的模型，请参阅[终端推理指南](../docs/inference.md)。

## English

Install the CPU or CUDA dependencies for offline inference using the [installation guide](../docs/installation_en.md). Run either command from the repository root. Once installed, the examples work offline without a checkpoint, tokenizer files, cameras, or a robot.

```bash
python examples/demo_act.py
python examples/demo_pi05.py
```

Each example generates a moving square in a 64 × 64 image and seven synthetic state values per frame. Both call SparkRT's `predict_chunk` without connecting to hardware.

- ACT uses a randomly initialized ResNet-18 and a small ACT encoder and decoder.
- Pi0.5 uses a tiny vision-language network and three action denoising steps. Local UTF-8 bytes and quantized state values stand in for the trained model's tokenizer.

The scripts select CUDA when available and otherwise use the CPU. They run one warmup and ten timed predictions. Use `--device cpu` or `--device cuda` to select a device and `--frames 30` to change the count. Pi0.5 also accepts `--instruction "Move the orange block"`.

Each frame prints `Action shape` and `First action` in the same format as the inference CLI. The ACT example predicts 100 steps per frame, giving `(100, 7)`. Pi0.5 predicts 50, giving `(50, 7)`. Each step contains seven values. Only the first step is displayed. `--frames` sets how many predictions to run, independently of the steps per prediction.

The examples create their model configurations in memory. For trained models, SparkRT reads `chunk_size` and `output_features.action.shape[0]` from the checkpoint's `config.json`, so shapes can vary.

After checking every prediction's shape and finiteness, the script reports `PASS`, mean latency, and FPS. Device information and the summary go to stderr. Only predictions go to stdout.

**Never send these random predictions to a robot.** The examples check the inference path only. They cannot measure a trained policy's accuracy, memory needs, speed, or task success. For trained checkpoints, see the [terminal inference guide](../docs/inference_en.md).
