# SparkRT

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

简体中文 | [English](README_EN.md)

SparkRT 是面向 SparkMind2 机器人策略的低延迟 Python 推理 SDK，支持 ACT 和 Pi0.5，可使用实时相机和机械臂状态，也可读取保存的观测。推理后端支持 PyTorch eager、CUDA Graph 和 TorchCompile。

## 快速开始

**没有模型或机械臂？** 按[安装指南](docs/installation.md)安装离线推理依赖后，在仓库根目录任选一个[离线示例](examples/README.md)。两个示例都使用随机权重和模拟输入，无需下载模型。输出仅用于检查推理流程，不能控制机械臂。

```bash
python examples/demo_act.py
python examples/demo_pi05.py
```

### 使用训练好的模型

1. 创建 Python 环境，选择 CPU 或 CUDA 版 PyTorch，并安装对应的 Windows 或 Linux 硬件依赖。见[安装指南](docs/installation.md)。
2. 准备完整的 SparkMind2 权重导出。在仓库根目录运行以下命令，查看权重需要的相机名称，并列出已连接的相机和串口。

   ```bash
   python -m sparkrt inspect --checkpoint ./models/act
   python -m sparkrt devices
   ```

3. 按模型中的相机名称编辑 [hardware.json](hardware.json)。文件里列出了两种写法。Windows 参考 `cam_head` 的 `usb_location`，Linux 参考 `cam_left` 的 `device_path`。按所用系统填写每台相机的实际地址和机械臂串口。RealSense 也可按序列号绑定。详见[终端推理指南](docs/inference.md)。
4. 换成自己的权重目录，选择下面一条命令预览一次预测。

   ```bash
   python infer.py --model act --checkpoint ./models/act --once
   python infer.py --model pi05 --checkpoint ./models/pi05 --instruction "Place the object on the tray" --once
   ```

## 文档

- [安装指南](docs/installation.md) · Python 环境、CPU / CUDA 构建和硬件依赖
- [终端推理指南](docs/inference.md) · Windows 和 Linux 实时推理与执行、离线推理
- [Python SDK 指南](docs/python_sdk.md) · 加载策略、构造观测、读取动作和使用运行时预设
- [后端集成](docs/INTEGRATION.md) · 服务集成、并发和生命周期
- [基准测试指南](docs/BENCHMARKS.md) · 比较推理延迟、显存占用和动作预测误差
- [开发脚本](scripts/README.md) · 测试、基准、评测和量化

## 许可证

[MIT License](LICENSE)
