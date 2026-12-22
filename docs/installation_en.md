# Installation Guide

[简体中文](installation.md) | English | [Project home](../README_EN.md)

## 1. Create a Python environment

Clone the repository and create a Python 3.12 environment.

```bash
git clone https://github.com/Synria-Robotics/SparkRT-Inference.git
cd SparkRT-Inference
conda create -n sparkrt python=3.12
conda activate sparkrt
```

## 2. Choose an installation

The commands below target Windows and Linux x86-64. Choose **one** CPU or CUDA
build per environment, and include the hardware extra if you will connect
cameras or an arm.

| Workflow | CPU | NVIDIA CUDA 12.8 |
| --- | --- | --- |
| Offline inference or Python SDK | `python -m pip install -e . -r requirements/torch-cpu.txt` | `python -m pip install -e . -r requirements/torch-cu128.txt` |
| Windows live inference and execution | `python -m pip install -e ".[windows]" -r requirements/torch-cpu.txt` | `python -m pip install -e ".[windows]" -r requirements/torch-cu128.txt` |
| Linux live inference and execution | `python -m pip install -e ".[linux]" -r requirements/torch-cpu.txt` | `python -m pip install -e ".[linux]" -r requirements/torch-cu128.txt` |

Pip installs SparkRT in editable mode and resolves the runtime dependencies
from its configured package index. These include NumPy, headless OpenCV,
SparkMind 2.0.0rc3 with Pi0.5 support, LeRobot 0.5.1, and Transformers 5.4.0.
The selected requirements file adds the official PyTorch wheel index and
selects the matching build of PyTorch 2.10.0 and TorchVision 0.25.0. Use the CUDA
build with a compatible NVIDIA GPU and driver.

Both hardware extras include the Alicia-M SDK and PySerial. The Windows extra
adds RealSense and FFmpeg support. The Linux extra includes the pinned RealSense
wheel on x86-64. Linux ARM64 and Jetson require platform-specific PyTorch and
TorchVision builds that satisfy the project's version requirements. Install a
compatible RealSense Python build separately when using RealSense on those
platforms.

## 3. Check the CLI

```bash
python -m sparkrt infer --help
```

SparkRT prints the selected device when inference starts. It uses CUDA when
PyTorch reports an available CUDA device, and CPU otherwise. You can specify
`--device cuda:0` or `--device cpu`.

After installation, see the [terminal inference guide](inference_en.md) or the [Python SDK guide](python_sdk_en.md).
