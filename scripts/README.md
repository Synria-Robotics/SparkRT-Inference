# scripts/

Run these scripts from the repository root after following the
[installation guide](../docs/installation_en.md). Use a CUDA environment
for GPU benchmarks. The quantization scripts require TorchAO. The LIBERO
runner also requires the SparkMind evaluation modules and LIBERO environment.

```bash
conda activate sparkrt
CUDA_VISIBLE_DEVICES=0 python scripts/bench/bench_pi05_runtime.py --help
```

Checkpoint paths are passed explicitly with `--checkpoint`. For repeated local
runs, set `SPARKRT_PI05_CHECKPOINT` and/or `SPARKRT_ACT_CHECKPOINT`.

---

## Tests

After installing the runtime dependencies, run the test suite from the repository root.

```bash
python -m pip install "pytest>=7"
python -m pytest tests/ -q
```

## bench/

| Script | Purpose |
|--------|---------|
| `bench_pi05_runtime.py` | **Main latency / memory / MAE benchmark.** Measures ms/chunk and steady GPU memory for any backend + step config. See the [benchmark guide](../docs/BENCHMARKS.md). |
| `bench_compile_pi05.py` | eager vs cudagraph vs torchcompile comparison (latency + action MAE). Quick three-way comparison. |
| `bench_latency.py` | Simple eager vs cudagraph two-way latency benchmark. |
| `profile_regions.py` | Non-invasive per-region CUDA-event profiler. Prints ms/chunk, calls/chunk, ms/call, %chunk breakdown. Run as `python scripts/bench/profile_regions.py [act\|pi05\|both]`. |
| `parity.py` | `run_parity(agent, obs, *, backend, ...)` helper imported by the parity runners. |
| `run_act_parity.py` | ACT parity check: eager vs cudagraph, expected max_abs_diff = 0. |
| `run_pi05_parity.py` | Pi0.5 parity check: eager vs cudagraph, expected max_abs_diff = 0. |
| `sdk_parity_smoke.py` | SDK parity: `Policy.step(Observation)` vs manual `session.select_action(obs)` for ACT + Pi0.5, expected max_abs_diff = 0. Run as `python scripts/bench/sdk_parity_smoke.py [act\|pi05\|both]`. |

## eval/

| Script | Purpose |
|--------|---------|
| `run_libero_eval_sparkrt.py` | **LIBERO task-success-rate runner.** Runs N episodes against LIBERO_object (or any LIBERO task) with a SparkRT-backed policy. Reports success/total + eval_ep_s. Primary tool for certifying lossy optimisations (step-count reduction, torchcompile, quantization). |

## quant/

| Script | Purpose |
|--------|---------|
| `export_pi05_int8_artifact.py` | Export a TorchAO INT8 weight-only artifact for a given quantization target (e.g. `paligemma_language_mlp_plus_vision_mlp`). Run once per checkpoint; output `.pt` file is loaded by the bench script. |
| `bench_pi05_int8_artifact.py` | Benchmark a pre-exported INT8 artifact: memory, latency, MAE vs bf16. Requires an artifact from `export_pi05_int8_artifact.py`. |
| `spike_pi05_quantization.py` | Quantization latency / memory spike for various target scopes. Exploratory; does not produce a persistent artifact. |

---

## Environment reference

```bash
# Run the main benchmark for the latency config
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
    python scripts/bench/bench_pi05_runtime.py \
    --checkpoint /path/to/pi05/pretrained_model \
    --backend torchcompile --num-steps 6 --schedule uniform

# LIBERO eval with a preset
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
    python scripts/eval/run_libero_eval_sparkrt.py \
    --checkpoint <ckpt_dir> --preset quality \
    --n-episodes 5 --seed 1000 \
    --output-dir runs/my_eval

# Export INT8 artifact, then benchmark it
CUDA_VISIBLE_DEVICES=0 \
    python scripts/quant/export_pi05_int8_artifact.py \
    --checkpoint /path/to/pi05/pretrained_model \
    --target paligemma_language_mlp_plus_vision_mlp \
    --output-dir runs/quant_artifact
CUDA_VISIBLE_DEVICES=0 \
    python scripts/quant/bench_pi05_int8_artifact.py \
    --checkpoint /path/to/pi05/pretrained_model \
    --artifact runs/quant_artifact/model_int8_pali_lang_mlp_vision_mlp_state.pt \
    --target paligemma_language_mlp_plus_vision_mlp --backend cudagraph
```
