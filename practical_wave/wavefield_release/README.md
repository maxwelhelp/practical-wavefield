# Wavefield research package

[Русская документация](README.ru.md) · [Repository overview](../../README.md)

This Python package reproduces the recent experiments in wave-based computation. It includes a spatial lattice with three-wave mixing and local plasticity, a coherent phase receiver, and matrix-state associative memory.

## Install and test

Run from this directory:

```bash
python -m pip install '.[spatial]'
python -m unittest discover -s tests
WAVEFIELD_TEST_CUDA=1 python -m unittest discover -s tests
```

Use a CUDA-enabled build of PyTorch for the GPU tests or benchmarks. Building the CUDA echo and fused receiver kernels requires `nvcc`.

## Reproduce the benchmarks

```bash
# Spoken digits with a held-out speaker
python -m wavefield.spoken --epochs 12 --batch 64 --seeds 17 61

# Synthetic phase and delay estimation on CUDA
python -m wavefield.phase_benchmark --device cuda:0 --seeds 17 61 91 \
  --batch 48 --steps 500 --test-cases 1536
python -m wavefield.phase_benchmark --summarize
python -m wavefield.receiver_calibration --device cuda:0 --fused
python -m wavefield.receiver_hold --device cuda:0

# Standard MQAR and the separate contextual overwrite stress test
python -m wavefield.mqar_benchmark --device cuda:0 --steps 480 --checkpoints
python -m wavefield.mqar_benchmark --device cuda:0 --extrapolate
python -m wavefield.context_memory --device cuda:0
python -m wavefield.context_memory --device cuda:0 --overwrite --episodes 48
```

The optional FLA checks require `flash-linear-attention==0.6.1` and its dependencies:

```bash
python -m wavefield.mqar_fla --device cuda:0
python -m wavefield.mqar_fla --device cuda:0 --mamba
```

## Results

- [Speech classification and ablations](results/spatial/comparison.json)
- [Coherent cascade and parameter budgets](results/coherent)
- [Phase receiver and matched CUDA timing](results/receiver/calibration.json)
- [Zoology MQAR and paired intervals](results/mqar/paired.json)
- [Historical hybrid memory and routing experiments](MEMORY.md)

The [Russian documentation](README.ru.md) has the complete protocols, additional commands, and checkpoint usage examples.
