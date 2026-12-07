"""Plot capacity limits, overwrite protection, hold dynamics and expansion."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path("practical_wave/results/memory")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("practical_wave/reports/residual_memory.png"),
    )
    args = parser.parse_args()
    capacity = json.loads((args.results / "residual_capacity.json").read_text())
    dynamics = json.loads((args.results / "residual_dynamics.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.7), layout="constrained")
    teal, red, gray = "#146C82", "#B44524", "#626A73"

    ax = axes[0, 0]
    for condition, style in (
        ("independent", "-"),
        ("correlated", "--"),
        ("half_rank", ":"),
    ):
        rows = [
            r
            for r in capacity["diagnosis"].values()
            if r["width"] == 32 and r["condition"] == condition
        ]
        for method, color, label in (
            ("delta", red, "Дельта"),
            ("batch_oracle", teal, "Точный линейный минимум"),
        ):
            y = [r["methods"][method]["nmse"]["untouched"] for r in rows]
            kind = {
                "independent": "независимые",
                "correlated": "коррелированные",
                "half_rank": "полранга",
            }[condition]
            ax.plot(
                [r["ratio"] for r in rows],
                y,
                ls=style,
                c=color,
                marker=".",
                label=f"{label}, {kind}",
            )
    ax.axvline(1, c=gray, alpha=0.5, lw=1)
    ax.set(
        title="Размерность и помехи, один банк N=32",
        xlabel="Пар на одну координату ключа",
        ylabel="NMSE нетронутых",
    )
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    names = (
        "oracle_delta",
        "oracle_guarded",
        "qr_blind_guarded",
        "ridge_blind_guarded",
        "weighted_qr_blind",
    )
    labels = (
        "Дельта,\nточный адрес",
        "Защита,\nточный адрес",
        "QR,\nбез меток",
        "Ridge,\nбез меток",
        "Взвешенный QR,\nбез меток",
    )
    rows = capacity["allocation"]["128_correlated"]
    indexes = np.arange(len(names))
    for shift, category, color, label in (
        (-0.18, "rewritten", teal, "Изменённые"),
        (0.18, "untouched", red, "Нетронутые"),
    ):
        ax.bar(
            indexes + shift,
            [100 * rows[name]["accuracy"][category] for name in names],
            0.34,
            color=color,
            label=label,
        )
    ax.set_xticks(indexes, labels)
    ax.set(
        title="128 коррелированных пар на четырёх банках",
        ylabel="Точность, %",
        ylim=(0, 110),
    )
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    tests = (
        "silence",
        "change",
        "unobservable_change",
        "impulse",
        "strong_impulse",
        "diffuse_noise",
    )
    labels = (
        "Тишина",
        "Смена со\nслабым\nсигналом",
        "Смена без\nсигнала",
        "Умеренный\nвсплеск",
        "Уверенная\nпомеха",
        "Размытый\nшум",
    )
    indexes = np.arange(len(tests))
    for shift, name, color, label in (
        (-0.24, "stateless", gray, "Без удержания"),
        (0, "bistable", red, "Защёлка"),
        (0.24, "novelty_release", teal, "Остаток управляет удержанием"),
    ):
        ax.bar(
            indexes + shift,
            [100 * dynamics["hold"][k][name]["accuracy"] for k in tests],
            0.22,
            color=color,
            label=label,
        )
    ax.set_xticks(indexes, labels)
    ax.set(title="Адаптивная защёлка", ylabel="Точность маршрута, %", ylim=(0, 114))
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1, 1]
    cases = ("128_independent", "128_correlated", "256_independent", "256_correlated")
    labels = (
        "128,\nнезависимые",
        "128,\nкоррелированные",
        "256,\nнезависимые",
        "256,\nкоррелированные",
    )
    indexes = np.arange(len(cases))
    variants = (
        (-0.3, "one_bank_native", gray, "32 моды"),
        (-0.1, "four_banks_native_oracle", teal, "4 × 32, точный адрес"),
        (0.1, "threshold_wide", red, "Порог 128, плотный вход"),
        (0.3, "threshold_local8", "#6E568F", "Порог 128, 8 входов на моду"),
    )
    for shift, name, color, label in variants:
        ax.bar(
            indexes + shift,
            [
                100 * dynamics["expansion"]["rows"][k][name]["accuracy"]["untouched"]
                for k in cases
            ],
            0.18,
            color=color,
            label=label,
        )
    ax.set_xticks(indexes, labels)
    ax.set(
        title="Расширение ключа, обычная дельта",
        ylabel="Точность нетронутых, %",
        ylim=(0, 112),
    )
    ax.legend(fontsize=7, loc="upper right")

    for ax in axes.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=145)


if __name__ == "__main__":
    main()
