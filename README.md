# Practical Wavefield

[Русская версия](README.ru.md)

Practical Wavefield is a research codebase for numerical wave-field computing. It covers spatial wave networks with local plasticity, Hamiltonian echo gradients on CUDA, coherent phase receivers, and recurrent associative memory. The repository includes source code, trained checkpoints, benchmark outputs, and experiment reports. The results are from numerical simulations and dataset experiments.

## Quick start

From the repository root, with Python 3.10 or newer:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install './practical_wave/wavefield_release[spatial]'
cd practical_wave/wavefield_release
python -m unittest discover -s tests
```

The test suite includes CPU checks. Set `WAVEFIELD_TEST_CUDA=1` to enable CUDA tests. The GPU benchmarks require a CUDA-enabled PyTorch installation. Compiling the custom receiver and echo kernels also requires `nvcc`. The packaged experiments were tested on a Tesla P40.

## Main experiments

| Experiment | Result | Evidence |
| --- | --- | --- |
| **Zoology MQAR** | On 32 associations at 3,984 bytes of recurrent state, the complex delta layer reached 90.82% and the matched DeltaNet recurrence reached 95.58%. The half-state target was missed. | [Report](practical_wave/reports/STANDARD_MQAR.md) · [Raw runs](practical_wave/wavefield_release/results/mqar/standard.json) |
| **Coherent phase receiver** | At 0 dB on the synthetic two-sensor task, interference readout reached 98.61% and power-only readout reached 14.17%. Learned GCC reached 98.63%. | [Report](practical_wave/reports/PHASE_RECEIVER.md) · [Raw runs](practical_wave/wavefield_release/results/receiver/gpu.json) |
| **Spatial speech classifier** | On held-out speakers, the 170-parameter field reached 40.22% on clean spoken digits. The 150-parameter GRU reached 30.44%, and larger digital models scored higher. | [Protocol and commands](practical_wave/wavefield_release/README.ru.md) · [Results](practical_wave/wavefield_release/results/spatial/comparison.json) |

There are additional studies on [wave memory](practical_wave/reports/MEMORY.md), [context routing](practical_wave/reports/CONTENT_ROUTING.md), [phase lenses](practical_wave/reports/PHASE_LENS.md), [capacity and protected writes](practical_wave/reports/RESIDUAL_MEMORY.md), [Hamiltonian echo](WAVE_ECHO_REPORT.md), and [RF amplifier modeling](practical_wave/README.md).

## Repository layout

- [`practical_wave/wavefield_release/`](practical_wave/wavefield_release) contains the installable package, tests, recent checkpoints, and raw results. Its [English README](practical_wave/wavefield_release/README.md) includes reproduction commands.
- [`practical_wave/`](practical_wave) contains the earlier applied experiments, reports, and results.
- [`field/`](field) contains the original lattice and wave simulation source used by the earlier experiments.

The speech loader fetches a pinned Free Spoken Digit Dataset archive and checks its checksum. The historical RF experiments use the OpenDPD captures listed in their README. Raw datasets and generated build artifacts are kept outside the repository.
