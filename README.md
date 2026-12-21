# SparkRT

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

简体中文 | [English](README_EN.md)

SparkRT 是面向 SparkMind2 机器人策略的低延迟 Python 推理 SDK，支持 ACT 和 Pi0.5，可使用实时相机和机械臂状态，也可读取保存的观测。推理后端支持 PyTorch eager、CUDA Graph 和 TorchCompile。

## 快速开始

1. 创建 Python 环境，选择 CPU 或 CUDA 版 PyTorch，并安装对应的 Windows 或 Linux 硬件依赖。见[安装指南](docs/installation.md)。
2. 准备完整的 SparkMind2 权重导出。在仓库根目录运行以下命令，查看权重需要的相机名称，并列出已连接的相机和串口。

   ```bash
   python -m sparkrt inspect --checkpoint ./models/act
   python -m sparkrt devices
   ```

3. 按权重里的相机名称编辑 [hardware.json](hardware.json)。Windows 填相机的 `usb_location` 和机械臂的 COM 口。Linux 填相机的 `device_path` 和机械臂的串口设备路径。RealSense 也可按序列号绑定。配置示例见[终端推理指南](docs/inference.md)。
4. 换成自己的权重目录，选择下面一条命令预览一次预测。

   ```bash
   python infer.py --model act --checkpoint ./models/act --once
   python infer.py --model pi05 --checkpoint ./models/pi05 --instruction "Place the object on the tray" --once
   ```

## 文档

- [安装指南](docs/installation.md) · Python 环境、CPU / CUDA 构建和硬件依赖
- [终端推理指南](docs/inference.md) · Windows 实时推理和执行、Linux 实时推理、离线推理
- [Python SDK 指南](docs/python_sdk.md) · 加载策略、构造观测、读取动作和使用运行时预设
- [后端集成](docs/INTEGRATION.md) · 服务集成、并发和生命周期
- [基准测试指南](docs/BENCHMARKS.md) · 比较推理延迟、显存占用和动作预测误差
- [开发脚本](scripts/README.md) · 测试、基准、评测和量化

## 许可证

[MIT License](LICENSE)
