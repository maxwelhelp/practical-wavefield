"""Can an online lag tensor recover coherent directions without coordinate labels?"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np


DIMENSIONS = 3
LAG = 3
HORIZON = 8
RATE = 0.001
SAMPLES = 14000
ADAPT_END = 8000
FIT_END = 11000
WEAK_DIRECTION = 0.2
SEEDS = range(7100, 7120)


def rotation(rng, dimension=DIMENSIONS):
    matrix, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    if np.linalg.det(matrix) < 0:
        matrix[:, -1] *= -1
    return matrix


def vector_trajectory(seed, isotropic=False, dimension=DIMENSIONS):
    rng = np.random.default_rng(seed)
    axes = rotation(rng, dimension)
    index = np.arange(SAMPLES)
    phases = rng.uniform(-np.pi, np.pi, 2)
    frequencies = rng.uniform([0.12, 0.29], [0.14, 0.33])
    waves = rng.normal(size=(SAMPLES, dimension))
    if not isotropic:
        waves[:, :2] = np.sqrt(2) * np.cos(index[:, None] * frequencies + phases)
    return waves @ axes.T, axes


def adapt(samples, lag=LAG, order=None):
    """Update a symmetric tensor using only the current and delayed vector."""
    dimension = samples.shape[1]
    tensor = np.zeros((dimension, dimension))
    current = samples[lag:] if lag else samples
    delayed = samples[:-lag] if lag else samples
    if order is not None:
        delayed = delayed[order]
    for x, y in zip(current, delayed):
        tensor += RATE * ((np.outer(x, y) + np.outer(y, x)) * 0.5 - tensor)
    return tensor


def directions(tensor):
    values, axes = np.linalg.eigh(tensor)
    return values[::-1], axes[:, ::-1]


def predict(samples, basis):
    """Measure retained predictive content with one frozen readout on separate blocks."""
    projected = samples @ basis
    features = np.column_stack((np.ones(len(samples) - 1), projected[1:], projected[:-1]))
    end = len(samples) - HORIZON
    features = features[:end - 1]
    target = samples[1 + HORIZON:]
    train = slice(ADAPT_END, FIT_END - HORIZON - 1)
    test = slice(FIT_END, None)
    x = features[train]
    weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 1e-3, x.T @ target[train])
    train_error = np.mean((x @ weights - target[train])**2)
    error = np.mean((features[test] @ weights - target[test])**2)
    scale = np.mean((target[test] - target[train].mean(axis=0))**2)
    return float(train_error), float(error / scale)


def trial(seed, dimension=DIMENSIONS):
    samples, actual = vector_trajectory(seed, dimension=dimension)
    adaptation = samples[:ADAPT_END]
    tensor = adapt(adaptation)
    eigenvalues, learned = directions(tensor)
    _, pca = directions(adapt(adaptation, lag=0))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 71]))
    wrong_order = rng.permutation(ADAPT_END - LAG)
    mismatched, _ = directions(adapt(adaptation, order=wrong_order))
    control, _ = vector_trajectory(seed, isotropic=True, dimension=dimension)
    noise_values, _ = directions(adapt(control[:ADAPT_END]))
    extra_rotation = rotation(rng, dimension)
    transformed = adapt(adaptation @ extra_rotation.T)
    residual = np.linalg.norm(transformed - extra_rotation @ tensor @ extra_rotation.T, ord="fro")
    axes = learned[:, :2]
    overlaps = abs(axes.T @ actual[:, :2])
    alignment = np.diag(overlaps).clip(0, 1)
    angles = np.degrees(np.arccos(alignment))
    fixed = [predict(samples, np.eye(dimension)[:, pair])
             for pair in combinations(range(dimension), 2)]
    return dict(seed=seed, angles_deg=angles.tolist(), learned_eigenvalues=eigenvalues.tolist(),
                phase_mismatch_eigenvalues=mismatched.tolist(), noise_eigenvalues=noise_values.tolist(),
                detected=int((eigenvalues > WEAK_DIRECTION).sum()),
                phase_mismatch_detected=int((mismatched > WEAK_DIRECTION).sum()),
                noise_detected=int((noise_values > WEAK_DIRECTION).sum()),
                rotation_residual=float(residual),
                forecast_nmse=dict(learned_axes=predict(samples, axes)[1],
                                   best_fixed_axes=min(fixed)[1],
                                   zero_lag_pca=predict(samples, pca[:, :2])[1],
                                   all_coordinates=predict(samples, np.eye(dimension))[1]))


def combination(seed, dimension):
    """Test whether a second candidate can find the planted response to a product."""
    samples, actual = vector_trajectory(seed, dimension=dimension)
    upstream = samples @ actual[:, :2]
    product = upstream[:, 0] * upstream[:, 1]
    generated = np.zeros(len(samples))
    for index, value in enumerate(product[:-1], 1):
        generated[index] = 0.5 * generated[index - 1] + 0.5 * value
    coupled = samples + 0.6 * generated[:, None] * actual[:, 2]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 81]))

    def use(data, shuffled=False):
        _, axes = directions(adapt(data[:ADAPT_END]))
        selected = axes[:, :2]
        components = data @ selected
        candidate = components[:-1, 0] * components[:-1, 1]
        residual = data[1:] - components[1:] @ selected.T
        # Learn the product direction on a later block. The first tensor is
        # already fixed when this block starts, so there is no training replay.
        learning = slice(ADAPT_END, FIT_END)
        available = candidate[learning].copy()
        if shuffled:
            rng.shuffle(available)
        scalar_mean = 0.0
        residual_mean = np.zeros(dimension)
        joint_mean = np.zeros(dimension)
        for count, (value, response) in enumerate(zip(available, residual[learning]), 1):
            scalar_mean += (value - scalar_mean) / count
            residual_mean += (response - residual_mean) / count
            joint_mean += (value * response - joint_mean) / count
        vector = joint_mean - scalar_mean * residual_mean
        norm = np.linalg.norm(vector)
        direction = vector / max(norm, 1e-15)
        score = abs(direction @ actual[:, 2])
        held_out = slice(FIT_END, None)
        held_response = residual[held_out] @ direction
        held_product = candidate[held_out]
        held_correlation = abs(np.corrcoef(held_response, held_product)[0, 1])
        return dict(norm=float(norm), angle_deg=float(np.degrees(np.arccos(np.clip(score, 0, 1)))),
                    future_correlation=float(held_correlation))

    return dict(seed=seed, coupled=use(coupled), phase_mismatch=use(coupled, shuffled=True),
                uncoupled=use(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/vector_polarization"))
    parser.add_argument("--dimension", type=int, choices=(3, 12), default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [trial(seed, dimension=args.dimension) for seed in SEEDS]
    forecasts = {name: float(np.mean([row["forecast_nmse"][name] for row in rows]))
                 for name in rows[0]["forecast_nmse"]}
    protocol = dict(dimensions=args.dimension, lag=LAG, horizon=HORIZON, rate=RATE,
                    samples=SAMPLES, adapt_end=ADAPT_END, fit_end=FIT_END,
                    direction_threshold=WEAK_DIRECTION, seeds=list(SEEDS))
    report = dict(protocol=protocol, trials=rows,
                  two_directions=sum(r["detected"] == 2 for r in rows),
                  false_detections_noise=sum(r["noise_detected"] for r in rows),
                  false_detections_mismatch=sum(r["phase_mismatch_detected"] for r in rows),
                  median_angle_deg=np.median([r["angles_deg"] for r in rows], axis=0).tolist(),
                  max_rotation_residual=max(r["rotation_residual"] for r in rows),
                  mean_forecast_nmse=forecasts)
    if args.dimension == 12:
        pairs = [combination(seed, args.dimension) for seed in SEEDS]
        report["product_probe"] = dict(
            detected=sum(r["coupled"]["norm"] > WEAK_DIRECTION for r in pairs),
            false_phase_mismatch=sum(r["phase_mismatch"]["norm"] > WEAK_DIRECTION for r in pairs),
            false_uncoupled=sum(r["uncoupled"]["norm"] > WEAK_DIRECTION for r in pairs),
            median_angle_deg=float(np.median([r["coupled"]["angle_deg"] for r in pairs])),
            median_heldout_correlation=float(np.median([r["coupled"]["future_correlation"] for r in pairs])),
            trials=pairs)
    path = args.output / "metrics.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = {key: value for key, value in report.items() if key != "trials"}
    if "product_probe" in summary:
        summary["product_probe"] = {key: value for key, value in summary["product_probe"].items() if key != "trials"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
