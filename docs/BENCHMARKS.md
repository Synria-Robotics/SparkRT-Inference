# Pi0.5 inference benchmarks

Compare execution backends on the same GPU with the same checkpoint.
The [benchmark script](../scripts/bench/bench_pi05_runtime.py) uses synthetic
observations and fixed noise. It expects a CUDA device and a Pi0.5 checkpoint
with two 256 × 256 RGB inputs named `image` and `image2` and an eight-value
state vector. For a different camera layout or state size, adapt `_obs()` to
match the checkpoint before running the benchmark.

## Run the comparison

Follow the [installation guide](installation_en.md) and select the CUDA build.
Run this command from the repository root with your checkpoint path.

```bash
python scripts/bench/bench_pi05_runtime.py --checkpoint /path/to/pi05/pretrained_model --backend eager,cudagraph,torchcompile --output runs/benchmark.json
```

## Read the report

- `latency_ms_per_chunk` reports the mean, standard deviation and timing samples
  after warmup. Measure startup separately if compilation time matters.
- `memory_after_load`, `memory_after_warmup` and `memory_steady` show how GPU
  memory use changes over the run.
- `mae_vs_eager` and `max_abs_vs_eager` compare predicted actions with the
  eager reference for the same input.

Keep the denoising schedule fixed when comparing backends. To evaluate a
shorter schedule, change only `--num-steps` and repeat the comparison.
For task success rates, run the [LIBERO evaluation](../scripts/README.md)
with a compatible checkpoint, using the same tasks and seeds for each backend.
