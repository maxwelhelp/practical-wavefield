# Practical Wavefield

[Русская версия](README.ru.md)

Practical Wavefield is a research codebase for numerical wave-field computing. It covers spatial wave networks with local plasticity, Hamiltonian echo gradients on CUDA, coherent phase receivers, and recurrent associative memory. The repository includes source code, trained checkpoints, benchmark outputs, and experiment reports. The results are from numerical simulations and dataset experiments.

## Field architecture

The [original spatial lattice](field/wave_network.py) implements the four elements in one evolving medium. A cell holds complex wave amplitudes whose magnitudes and phases determine the interactions. A resonator launches a wave into the lattice. The wave travels to a mixing junction, where it interacts with a local reference wave. The converted wave continues along the lattice and can excite another resonator.

| Element | What it is in the wave model |
| --- | --- |
| **Neuron** | A localized, pumped bistable resonator. A small disturbance decays. A strong enough disturbance starts a sustained oscillation, and nonlinear saturation bounds its amplitude. The state is the resonator amplitude. |
| **Axon** | A waveguide represented by a line of cells. A wave advances one cell per simulation tick, so a signal reaches downstream sites only after traversing the intervening cells. |
| **Dendrite** | A local three-wave mixing junction. An incoming amplitude `a` and a reference amplitude `p` drive an output band through the product `a·p`. Their phases determine how the new wave interferes with a wave already in that band. |
| **Synapse** | A local coupling coefficient `g` that controls how strongly waves interact or enter a resonator. A slow trace of transmitted power strengthens the coupling during activity. In quiet periods it relaxes toward its baseline. The resulting change affects later waves. |

In the [speech network](practical_wave/wavefield_release/wavefield/spatial.py), input resonators drive the three-wave mixer, the resulting wave travels down guides, and plastic couplings feed ten output resonators. The classifier reads the accumulated squared amplitudes of those resonators directly. [Implementation details and ablations](practical_wave/wavefield_release/README.md#spatial-field-architecture)

These four elements are implemented together in the original lattice and the speech network. The phase receiver and MQAR memory are separate experiments that use subsets of the field mechanisms. The repository models wave propagation numerically.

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

## Latest GPU results

The overwrite benchmark trained 12 memory operators across five seeds at up to 3,984 bytes of recurrent state. On 128 pairs, additive holographic memory retrieved 28.52% of new values and retained 19.19% of untouched values. Independent write and forget gates raised latest-value recall to 41.47% and retained 13.85%. Gated DeltaNet reached 70.02% and 12.58%. In a separate experiment with observed context IDs, an indexed table achieved 100% at 1,040 bytes. [Overwrite results and reproduction](practical_wave/wavefield_release/REBINDING.md)

The waveguide experiment found that learning fractional causal delays raised SHD accuracy from 71.60% to 73.41% across three seeds. The pure FP32 echo passed trajectory reconstruction at 1,000 steps and exceeded the error tolerance at 10,000. [Holographic recall, CUDA echo, and delays](practical_wave/wavefield_release/RESEARCH.md) · [Project guide in Russian](practical_wave/HANDOFF.md)

## Repository layout

- [`practical_wave/wavefield_release/`](practical_wave/wavefield_release) contains the installable package, tests, recent checkpoints, and raw results. Its [English README](practical_wave/wavefield_release/README.md) includes reproduction commands.
- [`practical_wave/`](practical_wave) contains the earlier applied experiments, reports, and results.
- [`field/`](field) contains the original lattice and wave simulation source used by the earlier experiments.

The speech loader fetches a pinned Free Spoken Digit Dataset archive and checks its checksum. The historical RF experiments use the OpenDPD captures listed in their README. Raw datasets and generated build artifacts are kept outside the repository.
