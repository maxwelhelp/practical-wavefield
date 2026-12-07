"""Plot the phase-lens, reference and drift measurements."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODELS = (
    "fixed",
    "random_lens",
    "matched_filters",
    "lens",
    "smooth_lens",
    "wide_filters",
)
MODEL_LABELS = (
    "Фикс.\nфильтры",
    "Случ.\nлинза",
    "Компакт.\nфильтры",
    "Линза",
    "Гладкая\nлинза",
    "Широкие\nфильтры",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("practical_wave/results/memory/phase_lens.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("practical_wave/reports/phase_lens.png")
    )
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4), layout="constrained")
    blue, orange = "#146C82", "#AD4229"
    index = np.arange(len(MODELS))
    probe = data["probe_holdout"]
    for offset, domain, label, color in [
        (-0.18, "id", "Новые каналы той же семьи", blue),
        (0.18, "new_channel", "Более сильные искажения", orange),
    ]:
        results = (
            np.array(
                [
                    [seed[domain][name]["accuracy"] for name in MODELS]
                    for seed in probe.values()
                ]
            )
            * 100
        )
        axes[0, 0].bar(
            index + offset, results.mean(axis=0), 0.34, label=label, color=color
        )
        for row in results:
            axes[0, 0].scatter(index + offset, row, s=6, c="black", zorder=3)
    axes[0, 0].set_xticks(index, MODEL_LABELS)
    axes[0, 0].set(
        title="Какая ветвь получила самый сильный отклик",
        ylabel="Точность, %",
        ylim=(0, 105),
    )
    axes[0, 0].legend(fontsize=8)

    mqar = data["mqar"]["new_channel_128"]
    for offset, key, label, color in [
        (-0.18, "updated", "Изменённые", blue),
        (0.18, "untouched", "Нетронутые", orange),
    ]:
        axes[0, 1].bar(
            index + offset,
            [100 * mqar[name]["accuracy"][key] for name in MODELS],
            0.34,
            label=label,
            color=color,
        )
    axes[0, 1].set_xticks(index, MODEL_LABELS)
    axes[0, 1].set(
        title="MQAR, 128 пар на сложном канале", ylabel="Точность, %", ylim=(0, 105)
    )
    axes[0, 1].legend(fontsize=8)

    names = ("raw", "frozen_reference", "causal_reference")
    index = np.arange(len(names))
    for offset, condition, label, color in [
        (-0.18, "repeating", "Плавный фон", blue),
        (0.18, "jump", "Скачок фона", orange),
    ]:
        axes[1, 0].bar(
            index + offset,
            [
                data["reference"][condition][name]["false_switches_per_100"]
                for name in names
            ],
            0.34,
            label=label,
            color=color,
        )
    axes[1, 0].set_xticks(
        index, ["Без опоры", "Фиксированная\nопора", "Обновляемая\nопора"]
    )
    axes[1, 0].set(
        title="Ложные переключения при повторяемом фоне", ylabel="На 100 запросов"
    )
    axes[1, 0].legend(fontsize=8)

    names = (
        "static_lens",
        "lens_delay_only",
        "lens_delay_phase",
        "static_filters",
        "filters_delay_phase",
    )
    factors = data["drift"]["128"]["cases"]
    index = np.arange(len(names))
    axes[1, 1].bar(
        index - 0.18,
        [100 * factors[name]["post_drift_route_accuracy"] for name in names],
        0.34,
        label="Правильный маршрут",
        color=blue,
    )
    axes[1, 1].bar(
        index + 0.18,
        [100 * factors[name]["accuracy"]["untouched"] for name in names],
        0.34,
        label="Нетронутые значения",
        color=orange,
    )
    axes[1, 1].set_xticks(
        index,
        [
            "Статич.\nлинза",
            "Линза +\nзадержка",
            "Линза +\nзадержка и фаза",
            "Статич.\nфильтры",
            "Фильтры +\nзадержка и фаза",
        ],
    )
    axes[1, 1].set(
        title="После дрейфа, без записей в память", ylabel="Точность, %", ylim=(0, 105)
    )
    axes[1, 1].legend(fontsize=8)
    for axis in axes.ravel():
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.20)
        axis.spines[["top", "right"]].set_visible(False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
