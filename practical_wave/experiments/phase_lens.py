"""Train phase front ends, then test MQAR, background rejection and drift."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..core.content import COSTS, ContentConfig, run_content
from ..core.lens import (
    DriftCalibrator,
    ReferencePort,
    fractional_shift,
    normalized_power,
    phase_field,
    phase_ports,
    tilt,
)
from .content_routing import CATEGORIES, KEY_WIDTH, PROFILES, episode
from .overwrite import codes, phase_vectors

WIDTH = 16
PORTS = np.array([0, 4, 8, 12])
FIXED = np.pad(PROFILES, ((0, 0), (3, 5))) / np.sqrt(PROFILES.shape[1])
TRAIN_SEEDS = (11, 31, 59)
SCALES = dict(id=(1.10, 0.17, 0.42), new_channel=(2.80, 0.33, 0.62))


def observed(source, rng, delay, slope, echo, lag, noise):
    direct = fractional_shift(source, delay)
    measured = tilt(direct + echo * fractional_shift(direct, lag), slope)
    measured *= np.exp(1j * rng.uniform(-np.pi, np.pi))
    measured += (
        noise * (rng.normal(size=WIDTH) + 1j * rng.normal(size=WIDTH)) / np.sqrt(2)
    )
    return measured


def raw_sources(seed, count, stress):
    rng = np.random.default_rng(seed)
    labels = np.arange(count) % 4
    rng.shuffle(labels)
    waves = PROFILES[labels].astype(complex)
    choose = rng.random(count)
    other = PROFILES[labels ^ 1]
    both = choose < (stress * 0.7)
    false = (choose >= stress * 0.7) & (choose < stress)
    waves[both] = 0.70 * waves[both] + 0.70j * other[both]
    waves[false] = 0.48 * waves[false] + 0.88j * other[false]
    return np.pad(waves, ((0, 0), (3, 5))), labels


def channels(waves, seed, domain):
    rng = np.random.default_rng(seed)
    limit, slope_limit, echo_limit = SCALES[domain]
    center_delay = rng.uniform(-0.45, 0.45) * limit
    center_slope = rng.uniform(-0.65, 0.65) * slope_limit
    wetness = rng.uniform(0.25, 1.0) * echo_limit
    echo_phase = rng.uniform(-np.pi, np.pi)
    lag = rng.integers(2, 5) if domain == "id" else rng.integers(3, 7)
    for i, wave in enumerate(waves):
        delay = np.clip(center_delay + rng.uniform(-limit, limit), -limit, limit)
        slope = np.clip(
            center_slope + rng.uniform(-slope_limit, slope_limit),
            -slope_limit,
            slope_limit,
        )
        echo = (
            rng.uniform(0.2, 1.0)
            * wetness
            * np.exp(1j * (echo_phase + rng.uniform(-0.5, 0.5)))
        )
        result = observed(
            wave, rng, delay, slope, echo, int(lag), 0.13 if domain == "id" else 0.20
        )
        if np.linalg.norm(wave) < 1e-12:
            result[:] = 0.0
        yield result


def data_matrix(seed, count, stress, domain):
    waves, labels = raw_sources(seed, count, stress)
    # Each 64-window batch has a separately sampled channel.
    rows = [
        np.array(list(channels(waves[i : i + 64], seed + 593 + 17 * i, domain)))
        for i in range(0, count, 64)
    ]
    return np.concatenate(rows), labels


def lens_torch(waves, phase):
    z = torch.fft.fft(waves, norm="ortho") * torch.exp(1j * phase[0])
    z = torch.fft.ifft(z, norm="ortho") * torch.exp(1j * phase[1])
    return torch.fft.fft(z, norm="ortho")[:, PORTS]


def fit(seed, steps):
    train, labels = data_matrix(1043 + seed, 3840, 0.12, "id")
    x = torch.tensor(train, dtype=torch.complex64)
    y = torch.tensor(labels)
    fixed = torch.tensor(FIXED, dtype=torch.complex64)
    rt = np.random.default_rng(seed)
    phase = rt.uniform(-np.pi, np.pi, (2, WIDTH))
    models = {"fixed": ("filter", FIXED), "random_lens": ("lens", phase)}
    for name in ("lens", "matched_filters", "wide_filters", "smooth_lens"):
        rng = np.random.default_rng(seed + 59)
        if name in ("lens", "smooth_lens"):
            weight = torch.nn.Parameter(torch.tensor(phase, dtype=torch.float32))
        else:
            original = np.eye(4) if name == "matched_filters" else FIXED
            weight = torch.nn.Parameter(
                torch.tensor(
                    original
                    + 0.06
                    * (
                        rng.normal(size=original.shape)
                        + 1j * rng.normal(size=original.shape)
                    ),
                    dtype=torch.complex64,
                )
            )
        opt = torch.optim.Adam([weight], lr=0.026)
        for _ in range(steps):
            subset = rng.integers(len(x), size=80)
            wave = x[subset]
            if name in ("lens", "smooth_lens"):
                out = lens_torch(wave, weight)
            else:
                filters = weight @ fixed if name == "matched_filters" else weight
                filters = torch.nn.functional.normalize(filters, p=2, dim=-1)
                out = wave @ filters.conj().T
            power = abs(out) ** 2 / (abs(wave) ** 2).sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-12)
            loss = torch.nn.functional.cross_entropy(18.0 * power, y[subset])
            if name == "smooth_lens":
                loss += 0.04 * (1.0 - torch.cos(weight[:, 1:] - weight[:, :-1])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        imp = weight.detach().numpy().astype(complex)
        if name in ("lens", "smooth_lens"):
            models[name] = ("lens", imp.real.copy())
        else:
            filters = imp @ FIXED if name == "matched_filters" else imp
            models[name] = (
                "filter",
                filters / np.linalg.norm(filters, axis=1, keepdims=True),
            )
    return models


def scout(waves, model):
    kind, weight = model
    ports = (
        phase_ports(waves, weight, PORTS) if kind == "lens" else waves @ weight.conj().T
    )
    return normalized_power(ports, waves)


def selectors(scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    largest = np.take_along_axis(scores, order[:, :2], axis=1)
    return order[:, 0], largest[:, 0], largest[:, 0] - largest[:, 1]


def calibrate(scores, labels):
    """Choose thresholds on fresh ID validation channels only."""
    which, strength, margin = selectors(scores)
    correct = which == labels
    options = []
    for floor in np.linspace(0.04, 0.68, 33):
        for separation in np.linspace(0.0, 0.42, 22):
            allowed = (strength >= floor) & (margin >= separation)
            right = np.mean(allowed & correct)
            wrong = np.mean(allowed & ~correct)
            options.append((right, wrong, float(floor), float(separation)))
    target = 0.62
    right, wrong, floor, margin = min(
        options, key=lambda row: (abs(row[0] - target), row[1], -row[3])
    )
    return dict(
        floor=floor,
        margin=margin,
        validation_correct_commit_rate=right,
        validation_wrong_commit_rate=wrong,
    )


def operating_curve(scores, labels, threshold):
    choice, strong, gap = selectors(scores)
    correct = choice == labels
    # A common monotone scaling produces a risk/coverage curve for all models.
    rows = []
    for factor in np.r_[np.linspace(0, 2.5, 51), 5.0]:
        accepted = (strong >= factor * threshold["floor"]) & (
            gap >= factor * threshold["margin"]
        )
        rows.append(
            dict(
                factor=float(factor),
                coverage=float(accepted.mean()),
                correct=float((accepted & correct).mean()),
                wrong=float((accepted & ~correct).mean()),
            )
        )
    return rows


def wrong_at_correct(operations, targets=(0.30, 0.45, 0.55)):
    """Interpolate between neighboring operating points for fixed correct traffic."""
    frontier = {}
    for right, wrong in operations:
        frontier[right] = min(wrong, frontier.get(right, 1.0))
    ordered = sorted(frontier.items())
    correct, wrong = np.asarray(ordered).T
    return {
        str(target): (
            float(np.interp(target, correct, wrong))
            if correct[0] <= target <= correct[-1]
            else None
        )
        for target in targets
    }


def evaluate_episode(scores, threshold, keys, book, actions, labels, kinds, expected):
    writes = actions == 1
    queries = actions == 2
    waves = np.zeros(
        (len(actions), WIDTH), complex
    )  # event framing, no extra feature input
    value = np.zeros((len(actions), book.shape[1]), complex)
    value[writes] = book[labels[writes]]
    config = ContentConfig(
        protect=True,
        confidence_score=threshold["floor"],
        confidence_margin=threshold["margin"],
        hold_score=0.5 * threshold["floor"],
    )
    y, written, branches, _, _, stats = run_content(
        waves, FIXED, keys, value, actions, config=config, measured_ports=scores
    )
    decisions = (y[queries] @ book.conj().T).real.argmax(axis=1)
    is_correct = decisions == labels[queries]
    return (
        np.bincount(kinds[queries], minlength=4),
        np.bincount(kinds[queries][is_correct], minlength=4),
        branches[queries],
        written,
        stats,
    )


def mqar_report(fits, episodes):
    result = {}
    for domain in SCALES:
        for pairs in (16, 32):
            rows = {}
            sweep = {
                name: {factor: np.zeros(3, int) for factor in (0.75, 1.0, 1.25)}
                for name in ("lens", "matched_filters", "wide_filters")
            }
            for fit_seed, models, thresholds in fits:
                for i in range(episodes):
                    seed = 900071 + 1231 * i + 7 * pairs
                    actions, ids, labels, kinds, signals, expected = episode(
                        seed, pairs, "overlap"
                    )
                    raw = np.pad(signals, ((0, 0), (3, 5)))
                    waves = np.array(list(channels(raw, seed + 9137, domain)))
                    ka, ba = codes(fit_seed, KEY_WIDTH)
                    keys, book = phase_vectors(ka)[ids], phase_vectors(ba)
                    writes = actions == 1
                    queries = actions == 2
                    names = list(models)
                    np.random.default_rng(i + fit_seed).shuffle(names)
                    for name in names:
                        row = rows.setdefault(
                            name,
                            dict(
                                accuracy_counts=np.zeros(4, int),
                                accuracy_hits=np.zeros(4, int),
                                route_hits=0,
                                correct_writes=0,
                                wrong_writes=0,
                                raw_route_hits=0,
                                attempts=0,
                                costs=np.zeros(len(COSTS), int),
                                active_ports=0,
                                scout_seconds=0.0,
                                port_focus_truth=0.0,
                            ),
                        )
                        begin = perf_counter()
                        probabilities = scout(waves, models[name])
                        row["scout_seconds"] += perf_counter() - begin
                        counts, hits, routed, written, cost = evaluate_episode(
                            probabilities,
                            thresholds[name],
                            keys,
                            book,
                            actions,
                            labels,
                            kinds,
                            expected,
                        )
                        decision = written >= 0
                        row["accuracy_counts"] += counts
                        row["accuracy_hits"] += hits
                        row["raw_route_hits"] += np.count_nonzero(
                            probabilities[queries].argmax(axis=1) == expected[queries]
                        )
                        row["route_hits"] += np.count_nonzero(
                            routed[:, 0] == expected[queries]
                        )
                        row["correct_writes"] += np.count_nonzero(
                            written[decision] == expected[decision]
                        )
                        row["wrong_writes"] += np.count_nonzero(
                            written[decision] != expected[decision]
                        )
                        row["attempts"] += int(writes.sum())
                        row["costs"] += cost
                        row["active_ports"] += int((routed >= 0).sum())
                        row["port_focus_truth"] += probabilities[
                            queries, expected[queries]
                        ].sum()
                        if name in sweep:
                            for factor, totals in sweep[name].items():
                                if factor == 1.0:
                                    alternate = written
                                else:
                                    calibrated = thresholds[name]
                                    gates = dict(
                                        floor=factor * calibrated["floor"],
                                        margin=factor * calibrated["margin"],
                                    )
                                    _, _, _, alternate, _ = evaluate_episode(
                                        probabilities,
                                        gates,
                                        keys,
                                        book,
                                        actions,
                                        labels,
                                        kinds,
                                        expected,
                                    )
                                chosen = alternate >= 0
                                totals += [
                                    np.count_nonzero(
                                        alternate[chosen] == expected[chosen]
                                    ),
                                    np.count_nonzero(
                                        alternate[chosen] != expected[chosen]
                                    ),
                                    writes.sum(),
                                ]
            finished = {name: finish(row) for name, row in rows.items()}
            for name, factors in sweep.items():
                finished[name]["write_threshold_sweep"] = [
                    dict(
                        factor=factor,
                        correct=int(right),
                        wrong=int(wrong),
                        attempts=int(attempts),
                    )
                    for factor, (right, wrong, attempts) in factors.items()
                ]
                finished[name]["interpolated_wrong_writes_at_equal_correct_rate"] = (
                    wrong_at_correct(
                        [
                            (right / attempts, wrong / attempts)
                            for right, wrong, attempts in factors.values()
                        ],
                        targets=(0.30, 0.45, 0.55, 0.60, 0.65, 0.70, 0.75),
                    )
                )
            result[f"{domain}_{pairs * 4}"] = finished
            print(f"{domain} {pairs * 4} MQAR finished", flush=True)
    return result


def finish(row):
    counts = row["accuracy_counts"]
    total = int(counts.sum())
    return dict(
        accuracy=dict(zip(CATEGORIES, (row["accuracy_hits"] / counts).tolist())),
        query_count=total,
        routed_accuracy=row["route_hits"] / total,
        immediate_port_accuracy=row["raw_route_hits"] / total,
        correct_writes=row["correct_writes"],
        wrong_writes=row["wrong_writes"],
        write_attempts=row["attempts"],
        mean_active_banks=row["active_ports"] / total,
        mean_true_port_energy=row["port_focus_truth"] / total,
        probe_seconds=row["scout_seconds"],
        memory_costs=dict(zip(COSTS, row["costs"].tolist())),
    )


def routing_only(waves, model, threshold, actions):
    score = scout(waves, model)
    zeros = np.zeros((len(waves), 1), complex)
    config = ContentConfig(
        confidence_score=threshold["floor"],
        confidence_margin=threshold["margin"],
        hold_score=0.5 * threshold["floor"],
    )
    _, _, route, _, _, _ = run_content(
        waves, FIXED, zeros, zeros, actions, config=config, measured_ports=score
    )
    return route[:, 0]


def background_stream(seed, condition):
    rng = np.random.default_rng(seed)
    block = 24
    regimes = (1, 2, 0, 3, 1, 2)
    length = block * len(regimes) + 6
    waves = np.empty((length, WIDTH), complex)
    labels = np.full(length, -1, int)
    blank = np.ones(length, bool)
    profile = 0.80 * np.pad(PROFILES[0], (3, 5)) + 0.35j * np.pad(PROFILES[2], (3, 5))
    alternate = 0.65 * np.pad(PROFILES[3], (3, 5)) + 0.4j * np.pad(PROFILES[0], (3, 5))
    for t in range(length):
        ref = alternate if condition == "jump" and t >= length // 2 else profile
        influence = (0.85 + 0.45 * np.sin(0.066 * t + seed)) * np.exp(
            1j * (0.023 * t + 0.3)
        )
        background = influence * ref
        background += 0.12 * (rng.normal(size=WIDTH) + 1j * rng.normal(size=WIDTH))
        if t < 6 or (t - 6) % 8 == 7:
            waves[t] = background
            continue
        regime = regimes[(t - 6) // block]
        labels[t] = regime
        blank[t] = False
        incoming = observed(
            np.pad(PROFILES[regime], (3, 5)),
            rng,
            rng.uniform(-0.75, 0.75),
            rng.uniform(-0.08, 0.08),
            0.18j,
            3,
            0.15,
        )
        waves[t] = incoming + background
    return waves, labels, blank


def switching_counts(route, labels):
    q = np.flatnonzero(labels >= 0)
    pred = route[q]
    true = labels[q]
    starts = np.r_[0, np.flatnonzero(true[1:] != true[:-1]) + 1, len(q)]
    detected, latency_samples, misses = 0, 0, 0
    for k in range(1, len(starts) - 1):
        start, end = starts[k], starts[k + 1]
        good = np.flatnonzero(pred[start:end] == true[start])
        if len(good) == 0:
            misses += 1
        else:
            detected += 1
            latency_samples += int((q[start + good[0]] - q[start]) * WIDTH)
    false = np.count_nonzero((pred[1:] != pred[:-1]) & (pred[1:] != true[1:]))
    return np.array(
        [
            len(q),
            np.count_nonzero(pred == true),
            false,
            detected,
            misses,
            latency_samples,
        ]
    )


def reference_report(fits, episodes):
    result = {}
    for condition in ("repeating", "jump"):
        collect = {
            name: np.zeros(7, int)
            for name in ("raw", "frozen_reference", "causal_reference")
        }
        for seed, models, thresholds in fits:
            for i in range(episodes):
                waves, labels, blank = background_stream(801 + i + seed, condition)
                actions = np.where(blank, 0, 2)
                for name in collect:
                    port = ReferencePort(WIDTH)
                    filtered = waves.copy()
                    if name != "raw":
                        for t, w in enumerate(waves):
                            filtered[t] = port.step(
                                w,
                                blank=blank[t],
                                update=name == "causal_reference" or t < 6,
                            )
                    route = routing_only(
                        filtered, models["lens"], thresholds["lens"], actions
                    )
                    collect[name][:6] += switching_counts(route, labels)
                    collect[name][6] += port.observations
        result[condition] = {
            name: dict(
                query_count=int(n),
                route_accuracy=right / n,
                false_switches=int(f),
                false_switches_per_100=100 * f / n,
                detected_transitions=int(ok),
                missed_transitions=int(miss),
                mean_extra_samples_to_detect=float(delay / max(1, ok)),
                reference_updates=int(updates),
            )
            for name, (n, right, f, ok, miss, delay, updates) in collect.items()
        }
    return result


def drift_stream(seed, raw, kinds):
    rng = np.random.default_rng(seed)
    reference = np.zeros(WIDTH, complex)
    reference[3:11] = np.exp(
        1j * np.array([0.0, 0.8, -2.1, 1.6, 0.2, 2.55, -1.1, -0.5])
    )
    cal = DriftCalibrator(
        reference, np.linspace(-2.5, 2.5, 21), np.linspace(-0.30, 0.30, 13)
    )
    delay_cal = DriftCalibrator(reference, cal.delays, np.array([0.0]))
    full = np.zeros_like(raw)
    delay_only = np.zeros_like(raw)
    waves = np.zeros_like(raw)
    first = int(np.flatnonzero(kinds >= 2)[0])
    sign = 1 if seed % 2 else -1
    samples = 0
    calibration_macs = np.zeros(2, int)
    times = np.empty(len(raw), int)
    total_errors = np.zeros(2)
    corrected_events = 0
    for i, source in enumerate(raw):
        progress = max(0.0, (i - first + 1) / max(1, len(raw) - first))
        delay = sign * 2.3 * progress
        slope = -sign * 0.29 * progress
        in_drift = i >= first
        if in_drift and ((i - first) % 8 == 0):
            blank_probe = observed(reference, rng, delay, slope, 0.10j, 3, 0.06)
            cal.observe_reference(blank_probe)
            delay_cal.observe_reference(blank_probe)
            samples += WIDTH
            calibration_macs += [cal.templates.size, delay_cal.templates.size]
        times[i] = i * WIDTH + samples
        wave = observed(source, rng, delay, slope, 0.10j, 3, 0.10)
        waves[i] = wave
        full[i] = cal.apply(wave) if in_drift else wave
        delay_only[i] = delay_cal.apply(wave) if in_drift else wave
        if in_drift:
            total_errors += [
                (delay - cal.current.delay) ** 2,
                (slope - cal.current.slope) ** 2,
            ]
            corrected_events += 1
    return (
        waves,
        full,
        delay_only,
        times,
        samples,
        calibration_macs,
        total_errors,
        corrected_events,
    )


def drift_report(fits, episodes):
    variants = {
        "static_lens": ("lens", 0),
        "lens_delay_only": ("lens", 2),
        "lens_delay_phase": ("lens", 1),
        "static_filters": ("matched_filters", 0),
        "filters_delay_phase": ("matched_filters", 1),
    }
    report = {}
    for pairs in (16, 32):
        totals = {
            name: dict(
                counts=np.zeros(4, int),
                hits=np.zeros(4, int),
                writes=0,
                wrong=0,
                route_hits=0,
                probe_samples=0,
                calibration_macs=0,
                corrected=0,
                warp_passes=0,
            )
            for name in variants
        }
        errs = np.zeros(2)
        corrected_total = 0
        for fit_seed, models, thresholds in fits:
            for i in range(episodes):
                seed = 53337 + 179 * i + pairs
                actions, ids, labels, kinds, signals, expected = episode(
                    seed, pairs, "clean"
                )
                raw = np.pad(signals, ((0, 0), (3, 5)))
                wave, full, delay, times, samples, macs, error, corrected = (
                    drift_stream(seed, raw, kinds)
                )
                first = int(np.flatnonzero(kinds >= 2)[0])
                ka, ba = codes(fit_seed, KEY_WIDTH)
                keys, book = phase_vectors(ka)[ids], phase_vectors(ba)
                writes = actions == 1
                queries = actions == 2
                after = kinds >= 2
                value = np.zeros((len(ids), book.shape[1]), complex)
                value[writes] = book[labels[writes]]
                history = {}
                for name, (model, index) in variants.items():
                    front = (wave, full, delay)[index]
                    probabilities = scout(front, models[model])
                    threshold = thresholds[model]
                    config = ContentConfig(
                        protect=True,
                        confidence_score=threshold["floor"],
                        confidence_margin=threshold["margin"],
                        hold_score=0.5 * threshold["floor"],
                    )
                    # Identical clock for all variants, including the blank
                    # calibration slots. The fixed control never sees probes.
                    y, written, branches, _, _, _ = run_content(
                        front,
                        FIXED,
                        keys,
                        value,
                        actions,
                        starts=times,
                        config=config,
                        measured_ports=probabilities,
                    )
                    history[name] = y[:first]
                    decoded = (y[queries] @ book.conj().T).real.argmax(axis=1)
                    good = decoded == labels[queries]
                    row = totals[name]
                    row["counts"] += np.bincount(kinds[queries], minlength=4)
                    row["hits"] += np.bincount(kinds[queries][good], minlength=4)
                    row["writes"] += np.count_nonzero(written >= 0)
                    row["wrong"] += np.count_nonzero(
                        (written >= 0) & (written != expected)
                    )
                    row["route_hits"] += np.count_nonzero(
                        branches[after, 0] == expected[after]
                    )
                    if index:
                        row["probe_samples"] += samples
                        row["calibration_macs"] += macs[index - 1]
                        row["corrected"] += corrected
                        row["warp_passes"] += (
                            (2 if index == 1 else 1) * corrected * WIDTH
                        )
                np.testing.assert_array_equal(
                    history["static_lens"], history["lens_delay_phase"]
                )
                np.testing.assert_array_equal(
                    history["static_lens"], history["lens_delay_only"]
                )
                np.testing.assert_array_equal(
                    history["static_filters"], history["filters_delay_phase"]
                )
                assert not np.any(writes[first:])
                errs += error
                corrected_total += corrected
        report[str(4 * pairs)] = dict(
            correction_rmse=dict(
                zip(
                    ("delay_samples", "phase_slope_rad_per_sample"),
                    np.sqrt(errs / corrected_total).tolist(),
                )
            ),
            cases={
                name: dict(
                    accuracy=dict(
                        zip(CATEGORIES, (row["hits"] / row["counts"]).tolist())
                    ),
                    post_drift_route_accuracy=row["route_hits"]
                    / int(sum(row["counts"][2:])),
                    committed_before_drift=int(row["writes"]),
                    wrong_commits_before_drift=int(row["wrong"]),
                    calibration_samples=int(row["probe_samples"]),
                    calibration_complex_mac=int(row["calibration_macs"]),
                    corrected_windows=int(row["corrected"]),
                    upper_bound_sample_rotations_or_interpolations=int(
                        row["warp_passes"]
                    ),
                )
                for name, row in totals.items()
            },
        )
        print(f"{4 * pairs} drift finished", flush=True)
    return report


def frontend_metadata():
    return dict(
        window=WIDTH,
        measured_ports=PORTS.tolist(),
        banks=4,
        real_parameter_budget=32,
        fixed=dict(real_trainable=0, compiled_complex_mac=4 * WIDTH),
        matched_filters=dict(
            real_trainable=32,
            compiled_complex_mac=4 * WIDTH,
            fixed_subspace_complex_constants=4 * WIDTH,
        ),
        wide_filters=dict(real_trainable=128, compiled_complex_mac=4 * WIDTH),
        lens=dict(
            real_trainable=32,
            staged_fft_butterflies=3 * (WIDTH // 2) * int(np.log2(WIDTH)),
            phase_rotations=2 * WIDTH,
            compiled_complex_mac=4 * WIDTH,
        ),
        random_lens=dict(real_trainable=0, frozen_phases=32),
        common=dict(energy_input_samples=WIDTH, detected_intensities=4),
        calibration_grid=dict(
            full_cached_complex_terms=21 * 13 * WIDTH,
            delay_only_cached_complex_terms=21 * WIDTH,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("practical_wave/results/memory/phase_lens.json"),
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--episodes", type=int, default=16)
    args = parser.parse_args()
    if min(args.steps, args.episodes) < 1:
        parser.error("steps and episodes must be positive")
    torch.set_num_threads(1)
    fits = []
    artifact = {}
    routing = {}
    for seed in TRAIN_SEEDS:
        models = fit(seed, args.steps)
        valid, val_labels = data_matrix(79033 + seed, 1280, 0.30, "id")
        thresholds = {
            name: calibrate(scout(valid, model), val_labels)
            for name, model in models.items()
        }
        fits.append((seed, models, thresholds))
        for name, (_, weight) in models.items():
            artifact[f"{seed}_{name}"] = weight
        routing[str(seed)] = {}
        for domain in SCALES:
            waves, labels = data_matrix(510367 + seed, 1280, 0.30, domain)
            rows = {}
            for name, model in models.items():
                power = scout(waves, model)
                choice, _, _ = selectors(power)
                curve = operating_curve(power, labels, thresholds[name])
                rows[name] = dict(
                    accuracy=float((choice == labels).mean()),
                    mean_true_port_energy=float(
                        power[np.arange(len(labels)), labels].mean()
                    ),
                    threshold=thresholds[name],
                    curve=curve,
                    interpolated_wrong_at_equal_correct_rate=wrong_at_correct(
                        [(row["correct"], row["wrong"]) for row in curve]
                    ),
                )
            routing[str(seed)][domain] = rows
        # A passive unitary lens redistributes, rather than creates, energy.
        physical = phase_field(valid, models["lens"][1])
        np.testing.assert_allclose(
            np.sum(abs(physical) ** 2, axis=1),
            np.sum(abs(valid) ** 2, axis=1),
            atol=1e-12,
        )
        compiled = phase_ports(np.eye(WIDTH), models["lens"][1], PORTS)
        np.testing.assert_allclose(valid @ compiled, physical[:, PORTS], atol=1e-12)
        print(f"front ends trained with seed {seed}", flush=True)
    result = dict(
        metadata=frontend_metadata(),
        train_steps=args.steps,
        episodes=args.episodes,
        seeds=TRAIN_SEEDS,
        validation_target_correct_commit_rate=0.62,
        channels=SCALES,
        probe_holdout=routing,
        mqar=mqar_report(fits, args.episodes),
        reference=reference_report(fits, args.episodes),
        drift=drift_report(fits, args.episodes),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), **artifact)
    print(args.output)


if __name__ == "__main__":
    main()
