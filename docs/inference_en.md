# Terminal Inference Guide

[简体中文](inference.md) | English | [Project home](../README_EN.md)

Run the commands below from the repository root. For live inference, install the `.[windows]` or `.[linux]` hardware extra for your platform. See the [installation guide](installation_en.md#2-choose-an-installation) for the commands.

## Prepare a Checkpoint

Keep the complete SparkMind2 ACT or Pi0.5 export from a trusted source.
The runtime reads `model.safetensors`, `config.json`, `policy_preprocessor.json`,
`policy_postprocessor.json`, and the normalization files they reference. Live
inference also needs `robot_io.json`. For Pi0.5, keep the tokenizer in a
`tokenizer/` directory inside or alongside the export, or in the local
Transformers cache.

```bash
python -m sparkrt inspect --checkpoint ./models/act
```

`inspect` reports the model type, camera and state requirements, and available
robot I/O metadata. Pass the export directory, its parent directory containing
`pretrained_model/`, or `model.safetensors` to `--checkpoint`. For inference,
select `--model act` or `--model pi05` to match the export. Pi0.5 also requires
`--instruction`.

## Live Hardware Requirements

When using live hardware, both operating systems expect an Alicia-M single-arm
checkpoint with six joint positions in radians and a measured gripper value in
the 0–1000 range. SparkRT reads the state from the robot. The camera bindings
and serial port are read from `hardware.json` in the current directory, or from
the file passed with `--hardware`.

> [hardware.json](../hardware.json) shows both formats. For each USB camera, follow the `cam_head` example (`usb_location`) on Windows or the `cam_left` example (`device_path`) on Linux.

## Windows Live Inference

Run the following commands in PowerShell.

### 1. Find the camera roles and connected devices

```powershell
python -m sparkrt inspect --checkpoint .\models\act
python -m sparkrt devices
```

Use the names under `cameras` in the `inspect` output as the keys in your
configuration. In the `devices` output, `realsense` lists RealSense devices,
`usb_cameras` lists external Windows webcams, and `serial_ports` lists COM
ports. Plug in one camera at a time if you need to identify its role. The
Windows webcam list excludes integrated cameras.

### 2. Edit the hardware configuration

Edit [hardware.json](../hardware.json) in the checkout. Copy each camera's full
`usb_location` from `devices` and set `robot_port` to the arm's COM port. The
values below are examples. Use a different device for each required camera,
and omit unused camera roles or set them to `null`.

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

A USB location follows the connector and hub path. Recheck it after moving a
camera to another port. A RealSense serial follows that camera and can be
written as `{"serial": "YOUR_REALSENSE_SERIAL"}` or a string. For an external
webcam, use `{"device_id": "DEVICE_ID_FROM_DEVICES"}` and copy the value from the
device output. Copy the JSON string as printed to preserve its escaped
backslashes. RealSense and ordinary USB cameras can be used together. The
optional top-level `camera_fps` defaults to 15 for RealSense streams. Use a rate
supported by the camera at the checkpoint's resolution.

### 3. Preview a live prediction

These commands read the cameras and robot state and print one prediction.

```powershell
python infer.py --model act --checkpoint .\models\act --hardware .\hardware.json --once
python infer.py --model pi05 --checkpoint .\models\pi05 --hardware .\hardware.json --instruction "Place the object on the tray" --once
```

The CLI reports the PyTorch device and startup timings. A successful run
prints `Action shape` and `First action`.

### 4. Execute on an Alicia-M follower

Power on and enable the arm, disconnect it from other controllers, and clear
its workspace. Add `--execute` to send motion targets. Start with `--once`
to predict one chunk and send up to its first eight targets.

```powershell
python infer.py --model act --checkpoint .\models\act --hardware .\hardware.json --execute --once
```

Omit `--once` for continuous execution. SparkRT reads cameras and predicts the
next action chunk in the background, blends the joint targets between chunks,
and requests a hold at the measured position if the buffer runs out.

```powershell
python infer.py --model pi05 --checkpoint .\models\pi05 --hardware .\hardware.json --instruction "Place the object on the tray" --execute --speed 1.1
```

The default target send rate is 15 Hz. `--speed` scales the send rate and the
SDK's joint and gripper speeds. Press Ctrl+C to stop sending motion targets and
request a hold when feedback is still available. Use the arm's physical
emergency stop if communication is lost.

## Linux Live Inference and Execution

Run the following commands in a Linux terminal.

### 1. Find the camera roles and connected devices

```bash
python -m sparkrt inspect --checkpoint ./models/act
python -m sparkrt devices
```

In `v4l2_cameras`, select each camera's color capture device and copy its
`device_path`. Prefer a stable `/dev/v4l/by-path/...` or `/dev/v4l/by-id/...`
entry when available. For RealSense, use the camera's `serial` from
`realsense`. Copy the Alicia-M serial path from `serial_ports`. The selected
camera and serial devices must be accessible to the current user.

### 2. Edit the hardware configuration

Set each required camera key from `inspect` and replace the example paths
in [hardware.json](../hardware.json). Use one physical device per camera role.
A RealSense role can use `{"serial": "YOUR_REALSENSE_SERIAL"}` in place of
`device_path`. The optional top-level `camera_fps` defaults to 15.

```json
{
  "cameras": {
    "cam_head": {"device_path": "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3:1.0-video-index0"},
    "cam_left": {"device_path": "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:5:1.0-video-index0"}
  },
  "robot_port": "/dev/ttyUSB0"
}
```

### 3. Run live prediction

On Linux the CLI reads live cameras and robot feedback and prints the
predicted actions. Use `--once` for a single prediction or Ctrl+C to stop
continuous output.

```bash
python infer.py --model act --checkpoint ./models/act --hardware ./hardware.json --once
python infer.py --model pi05 --checkpoint ./models/pi05 --hardware ./hardware.json --instruction "Place the object on the tray" --once
```

### 4. Execute actions on an Alicia-M follower

**These commands move the arm and gripper.** Preview the prediction first and verify the cameras, serial port and initial pose. The model must output six absolute joint angles in radians and one gripper target. Clear the workspace and keep the physical emergency stop within reach before enabling the follower.

Choose one command for your model. With `--execute --once`, the arm receives up to eight targets from one prediction, followed by a request to hold its measured position.

ACT

```bash
python infer.py --model act --checkpoint ./models/act --hardware ./hardware.json --execute --speed 0.25 --once
```

π0.5

```bash
python infer.py --model pi05 --checkpoint ./models/pi05 --hardware ./hardware.json --instruction "Place the object on the tray" --execute --speed 0.25 --once
```

After checking the motion, remove `--once` for continuous execution. Press Ctrl+C to stop. The program requests a hold if feedback is available. Use the physical emergency stop if communication fails or motion is unexpected.

## Offline Inference from the Terminal

Skip this section if you only use live cameras and robot feedback.

1. Save one JPEG per camera listed by `inspect`. Name each file
   `<camera>.jpg` using the exact checkpoint key. For example, a checkpoint
   with `cam_head` and `cam_left` expects `cam_head.jpg` and `cam_left.jpg`
   in the directory passed to `--images-dir`.
2. Use the state recorded alongside those images, in the checkpoint's order
   and units. The zero values below illustrate the syntax for a seven-value
   state. Replace them with the values for your observation.
3. Run the command for your checkpoint. The Pi0.5 example uses the CUDA build.

   ```bash
   python -m sparkrt infer --model act --checkpoint ./models/act --images-dir ./observations --state 0 0 0 0 0 0 0 --device cpu
   python -m sparkrt infer --model pi05 --checkpoint ./models/pi05 --images-dir ./observations --state 0 0 0 0 0 0 0 --instruction "Place the object on the tray" --device cuda:0
   ```

   Each command prints the action chunk shape and its first predicted action.
   `python infer.py` from the checkout accepts the same flags as
   `python -m sparkrt infer`.
