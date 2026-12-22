# 终端推理指南

简体中文 | [English](inference_en.md) | [项目首页](../README.md)

在仓库根目录运行以下命令。实时推理前，请按系统安装 `.[windows]` 或 `.[linux]` 硬件扩展。相关命令见[安装指南](installation.md#2-选择安装方式)。

## 准备检查点

从可信来源取得并保留完整的 SparkMind2 ACT 或 Pi0.5 导出目录。运行时会读取 `model.safetensors`、`config.json`、`policy_preprocessor.json`、`policy_postprocessor.json`，以及配置引用的归一化文件。实机推理还需要 `robot_io.json`。Pi0.5 的分词器可放在导出目录内或同级的 `tokenizer/` 目录，也可以使用 Transformers 的本地缓存。

```bash
python -m sparkrt inspect --checkpoint ./models/act
```

`inspect` 会显示模型类型、相机和状态要求，以及可用的机器人 I/O 信息。`--checkpoint` 可指向导出目录、包含 `pretrained_model/` 的上一级目录，或 `model.safetensors`。推理时按检查点类型选择 `--model act` 或 `--model pi05`。Pi0.5 还需要 `--instruction`。

## 实时硬件要求

Windows 和 Linux 的实时硬件输入都要求 Alicia-M 单臂检查点。状态由六个弧度制关节位置和一个范围为 0–1000 的夹爪测量值组成，SparkRT 会直接从机械臂读取。在当前目录的 `hardware.json` 中填写相机绑定和串口，也可以用 `--hardware` 指定其他配置文件。

> [hardware.json](../hardware.json) 同时展示了两种写法。配置各路 USB 相机时，Windows 参考 `cam_head` 的 `usb_location`，Linux 参考 `cam_left` 的 `device_path`。

## Windows 实时推理和执行

在 PowerShell 中运行以下命令。

### 1. 查找相机角色和已连接设备

```powershell
python -m sparkrt inspect --checkpoint .\models\act
python -m sparkrt devices
```

把 `inspect` 输出中的 `cameras` 名称用作配置键。`devices` 的 `realsense` 列出 RealSense，`usb_cameras` 列出 Windows 外接摄像头，`serial_ports` 列出 COM 串口。需要辨认相机角色时，可以逐台插入并观察列表变化。Windows 的普通摄像头列表会排除集成摄像头。

### 2. 编辑硬件配置

编辑仓库中的 [hardware.json](../hardware.json)。从 `devices` 复制各相机的完整 `usb_location`，并把 `robot_port` 设为机械臂的 COM 口。下方是虚构示例。每个必需的相机角色使用不同的设备。未使用的角色可以省略或设为 `null`。

```json
{
  "cameras": {
    "cam_head": {"usb_location": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(3)"},
    "cam_left": {"usb_location": "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(5)"},
    "cam_right": null,
    "cam_aux1": null,
    "cam_aux2": null
  },
  "robot_port": "COM7"
}
```

USB 地址对应插口和集线器路径。换插口后重新核对地址。RealSense 序列号随相机本身，可写成 `{"serial": "YOUR_REALSENSE_SERIAL"}` 或直接填写字符串。外接普通摄像头可写成 `{"device_id": "DEVICE_ID_FROM_DEVICES"}`，从设备输出复制对应的值。按原样复制 JSON 字符串，以保留其中的反斜杠转义。RealSense 和普通 USB 相机可以混用。RealSense 读取可选的顶层 `camera_fps`，默认 15。选择该相机在检查点所需分辨率下支持的帧率。

### 3. 预览一次实时预测

这些命令读取相机和机器人状态，并打印一次预测。

```powershell
python infer.py --model act --checkpoint .\models\act --hardware .\hardware.json --once
python infer.py --model pi05 --checkpoint .\models\pi05 --hardware .\hardware.json --instruction "Place the object on the tray" --once
```

命令行会显示 PyTorch 设备和各启动阶段耗时。预测成功后，会打印 `Action shape` 和 `First action`。

### 4. 在 Alicia-M 操作臂上执行

给机械臂上电并使能，让其他控制程序释放设备，并清理机械臂的工作空间。加上 `--execute` 后就会发送动作目标。可先使用 `--once` 预测一个动作块，并执行其中最多八个目标。

```powershell
python infer.py --model act --checkpoint .\models\act --hardware .\hardware.json --execute --once
```

去掉 `--once` 可连续执行。SparkRT 在后台读取相机并预测下一段动作，对相邻动作块的关节目标进行平滑衔接。动作缓冲用完时，会请求保持在当前实测位置。

```powershell
python infer.py --model pi05 --checkpoint .\models\pi05 --hardware .\hardware.json --instruction "Place the object on the tray" --execute --speed 1.1
```

默认每秒发送 15 个目标。`--speed` 会调整发送频率以及 SDK 的关节和夹爪速度。按 Ctrl+C 可停止发送动作目标，反馈仍可用时会请求保持当前位置。通信丢失时，请使用机械臂的物理急停。

## Linux 实时推理和执行

在 Linux 终端运行以下命令。

### 1. 查找相机角色和已连接设备

```bash
python -m sparkrt inspect --checkpoint ./models/act
python -m sparkrt devices
```

在 `v4l2_cameras` 中选择每台相机的彩色采集设备，复制其 `device_path`。存在稳定的 `/dev/v4l/by-path/...` 或 `/dev/v4l/by-id/...` 时优先使用。RealSense 使用 `realsense` 中的 `serial`。从 `serial_ports` 复制 Alicia-M 的串口路径。运行程序的用户需要有权访问所选摄像头和串口。

### 2. 编辑硬件配置

用 `inspect` 返回的必需相机键填写 [hardware.json](../hardware.json)，并替换示例设备路径。每个角色对应一台物理相机。RealSense 可以用 `{"serial": "YOUR_REALSENSE_SERIAL"}` 代替 `device_path`。可选的顶层 `camera_fps` 默认是 15。

```json
{
  "cameras": {
    "cam_head": {"device_path": "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3:1.0-video-index0"},
    "cam_left": {"device_path": "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:5:1.0-video-index0"}
  },
  "robot_port": "/dev/ttyUSB0"
}
```

### 3. 运行实时预测

Linux 上的 CLI 读取实时相机画面和机械臂反馈，并打印预测动作。使用 `--once` 预测一次，或按 Ctrl+C 停止连续输出。

```bash
python infer.py --model act --checkpoint ./models/act --hardware ./hardware.json --once
python infer.py --model pi05 --checkpoint ./models/pi05 --hardware ./hardware.json --instruction "Place the object on the tray" --once
```

### 4. 让 Alicia-M 从臂执行动作

**以下命令会驱动机械臂和夹爪。** 先按上一步预览预测，确认相机、串口和初始姿态正确。模型应输出 6 个关节的绝对角度（弧度）和 1 个夹爪目标。清空工作区域，确保物理急停触手可及，再使能从臂。

按模型选择一条命令。加上 `--execute --once` 后会执行一次预测中的前 8 步或更少，随后尝试保持当前位置。

ACT

```bash
python infer.py --model act --checkpoint ./models/act --hardware ./hardware.json --execute --speed 0.25 --once
```

π0.5

```bash
python infer.py --model pi05 --checkpoint ./models/pi05 --hardware ./hardware.json --instruction "Place the object on the tray" --execute --speed 0.25 --once
```

确认动作符合预期后，可去掉 `--once` 连续执行。按 Ctrl+C 停止，反馈正常时程序会请求保持当前位置。通信中断或动作异常时请使用物理急停。

## 终端离线推理

如果只用实时相机和机械臂，可以跳过这一节。

1. 为 `inspect` 列出的每个相机角色保存一张 JPEG，文件名使用检查点里的准确键名，格式为 `<相机名>.jpg`。例如，使用 `cam_head` 和 `cam_left` 的检查点需要在 `--images-dir` 指定的目录下提供 `cam_head.jpg` 和 `cam_left.jpg`。
2. 使用与这些图像同时记录的状态，按检查点要求的顺序和单位填写。示例中的零用于演示七维状态的写法，请换成实际观测值。
3. 选择对应检查点的命令。Pi0.5 示例使用 CUDA 构建。

   ```bash
   python -m sparkrt infer --model act --checkpoint ./models/act --images-dir ./observations --state 0 0 0 0 0 0 0 --device cpu
   python -m sparkrt infer --model pi05 --checkpoint ./models/pi05 --images-dir ./observations --state 0 0 0 0 0 0 0 --instruction "Place the object on the tray" --device cuda:0
   ```

   每条命令会打印动作块的形状和第一条预测动作。在仓库目录执行 `python infer.py`，可使用和 `python -m sparkrt infer` 相同的参数。
