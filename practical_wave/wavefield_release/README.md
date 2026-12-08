# Wavefield research package

[Русская документация](README.ru.md) · [Repository overview](../../README.md)

This Python package reproduces the recent experiments in wave-based computation. It includes a spatial lattice with three-wave mixing and local plasticity, a coherent phase receiver, and matrix-state associative memory.

## Spatial field architecture

The [spatial lattice](../../field/wave_network.py) simulates traveling complex amplitudes and localized resonators. Its junction couples three modes. If `a` is the incident wave, `p` is the reference wave, and `b` is the converted wave, the local source for `b` is proportional to `−i g a p`. Reciprocal terms update the incident and reference waves as part of the same interaction.

| Element | Operator in the spatial network |
| --- | --- |
| **Neuron** | [`oscillator`](wavefield/lattice.py#L71) updates the local amplitude. Small perturbations decay. Pumping and saturation sustain a bounded oscillation after a sufficiently strong pulse. |
| **Axon** | [`advance`](wavefield/lattice.py#L105) moves the wave one cell per tick. The speech model uses two cells per output guide by default. |
| **Dendrite** | [`plan` and `launch`](wavefield/spatial.py#L53) set up the incident and reference modes for three-wave mixing. The mixer sends one output quadrature into each guide. |
| **Synapse** | [`flux_update`](wavefield/lattice.py#L95) tracks the local transmitted power and updates the coupling conductance for the next tick. With no sustained input, the conductance relaxes toward its baseline. |

The [speech model](wavefield/spatial.py#L120) runs a bank of input resonators, three-wave mixing, finite-delay guides, plastic conductances, and bistable output resonators in order. Each of the ten output detectors integrates the square of its resonator amplitude. The largest detector reading gives the predicted digit. The model has no learned classification head. [Integration tests](tests/test_spatial_field.py) check delayed arrival, threshold behavior, changes in conductance, and the loss of output when mixing is disabled.

Supervised training adjusts the three-wave mixing coefficients. CUDA echo computes their gradients within the conservative mixer. Discrete backpropagation handles the downstream dynamics. The conductances at the output resonators also adapt during inference using the local power trace.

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

## Holographic memory, long echo, and trainable waveguides

A single complex vector is used for additive holographic recall. The overwrite benchmark separates latest-value accuracy from retention of untouched pairs. At 128 pairs and 3,984 bytes, independent write and forget gates reached 41.47% and 13.85%. Gated DeltaNet reached 70.02% and 12.58%. The same study tests 32 and 64 pairs, phase binding with observable contexts, and a capacity model against random-phase simulations. [Overwrite results and commands](REBINDING.md)

The long-horizon CUDA study measures trajectory and gradient error separately. The trainable waveguide study compares fractional delays against frozen delays and a compact spiking network on SHD and SSC. Install the `spiking` extra for those experiments. [Results and commands](RESEARCH.md) · [Project guide in Russian](../HANDOFF.md)
