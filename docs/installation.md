# 安装指南

简体中文 | [English](installation_en.md) | [项目首页](../README.md)

## 1. 创建 Python 环境

克隆仓库并创建 Python 3.12 环境。

```bash
git clone https://github.com/Synria-Robotics/SparkRT-Inference.git
cd SparkRT-Inference
conda create -n sparkrt python=3.12
conda activate sparkrt
```

## 2. 选择安装方式

以下命令适用于 Windows 和 Linux x86-64。每个环境只选一种 CPU 或 CUDA 构建。需要连接相机或机械臂时，选择对应的硬件扩展。

| 用途 | CPU | NVIDIA CUDA 12.8 |
| --- | --- | --- |
| 离线推理或 Python SDK | `python -m pip install -e . -r requirements/torch-cpu.txt` | `python -m pip install -e . -r requirements/torch-cu128.txt` |
| Windows 实时推理和执行 | `python -m pip install -e ".[windows]" -r requirements/torch-cpu.txt` | `python -m pip install -e ".[windows]" -r requirements/torch-cu128.txt` |
| Linux 实时推理和执行 | `python -m pip install -e ".[linux]" -r requirements/torch-cpu.txt` | `python -m pip install -e ".[linux]" -r requirements/torch-cu128.txt` |

Pip 会以可编辑模式安装 SparkRT，并从配置的包索引解析运行依赖，包括 NumPy、无界面版 OpenCV、支持 Pi0.5 的 SparkMind 2.0.0rc3、LeRobot 0.5.1 和 Transformers 5.4.0。选定的 requirements 文件会加入官方 PyTorch wheel 索引，并选择 PyTorch 2.10.0 和 TorchVision 0.25.0 的对应构建。CUDA 构建需要兼容的 NVIDIA 显卡和驱动。

两个硬件扩展都包括 Alicia-M SDK 和 PySerial。Windows 扩展还提供 RealSense 和 FFmpeg 支持，Linux 扩展包含固定版本的 x86-64 RealSense wheel。Linux ARM64 和 Jetson 需要符合项目版本要求的平台专用 PyTorch 和 TorchVision 构建。若在这些平台上使用 RealSense，还需要单独安装兼容的 RealSense Python 构建。

## 3. 确认命令行可用

```bash
python -m sparkrt infer --help
```

推理启动时会显示实际使用的设备。PyTorch 检测到可用的 CUDA 设备时，SparkRT 默认使用 CUDA，否则使用 CPU。也可用 `--device cuda:0` 或 `--device cpu` 指定。

安装完成后，查看[终端推理指南](inference.md)或 [Python SDK 指南](python_sdk.md)。
