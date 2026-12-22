# SparkRT

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[简体中文](README.md) | English

SparkRT is a low-latency Python inference SDK for SparkMind2 robot policies. It runs ACT and Pi0.5 with live camera and robot state inputs or saved observations. It supports eager PyTorch, CUDA Graphs, and TorchCompile.

## Quick Start

**No checkpoint or robot?** Follow the [installation guide](docs/installation_en.md) for offline inference, then run either [offline example](examples/README.md#english) from the repository root. Both use random weights and synthetic inputs without downloading a model. Use the outputs only to check the inference pipeline. Never send them to hardware.

```bash
python examples/demo_act.py
python examples/demo_pi05.py
```

### Using a trained model

1. Create a Python environment, choose a CPU or CUDA PyTorch build, and install the hardware dependencies for Windows or Linux. See the [installation guide](docs/installation_en.md).
2. Prepare a complete SparkMind2 checkpoint export. From the repository root, run these commands to inspect the camera names required by the checkpoint and list connected cameras and serial ports.

   ```bash
   python -m sparkrt inspect --checkpoint ./models/act
   python -m sparkrt devices
   ```

3. Edit [hardware.json](hardware.json) using the camera names from the checkpoint. The file shows both formats. On Windows, follow the `cam_head` example (`usb_location`). On Linux, follow `cam_left` (`device_path`). Enter each camera's actual address and the arm's serial port. RealSense cameras also support serial numbers. See the [terminal inference guide](docs/inference_en.md).
4. Substitute your checkpoint directory and run one of these commands to preview a prediction.

   ```bash
   python infer.py --model act --checkpoint ./models/act --once
   python infer.py --model pi05 --checkpoint ./models/pi05 --instruction "Place the object on the tray" --once
   ```

## Documentation

- [Installation guide](docs/installation_en.md) · Python environment, CPU / CUDA builds, and hardware dependencies
- [Terminal inference guide](docs/inference_en.md) · Live inference and execution on Windows and Linux, and offline inference
- [Python SDK guide](docs/python_sdk_en.md) · Policy loading, observations, predicted actions, and runtime presets
- [Backend integration](docs/INTEGRATION.md) · Service integration, concurrency, and lifecycle
- [Benchmark guide](docs/BENCHMARKS.md) · Compare latency, GPU memory use and action prediction errors
- [Developer scripts](scripts/README.md) · Tests, benchmarks, evaluation, and quantization

## License

[MIT License](LICENSE)
