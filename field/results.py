"""Render the measured outcomes as a compact Russian report."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def read(root, path, default):
    target = root / path
    return json.loads(target.read_text()) if target.exists() else default


def average(values):
    observed = [v for v in values if v is not None]
    return float(np.mean(observed)) if observed else None


def number(value, digits=4):
    return "—" if value is None else f"{value:.{digits}g}"


def grouped(runs, key):
    groups = defaultdict(list)
    for row in runs:
        groups[key(row)].append(row)
    return groups


def report(root):
    pilot = read(root, "pilot/metrics.json", {}).get("runs", [])
    main = read(root, "main/metrics.json", None) or read(root, "main/primary.json", {})
    composition = read(root, "composition-main/metrics.json", {})
    audit = read(root, "main/audit.json", []) or read(root, "pilot/audit.json", [])
    pilot_composition = read(root, "composition-pilot/metrics.json", {})
    text = ["# Результаты эксперимента", "",
            "## Пилот", "",
            "| Радиус | Запуски | RMS эффекта через 8 тактов | Средний Q через 8 тактов | Ошибка цели | Ошибка случайного выбора |",
            "|---:|---:|---:|---:|---:|---:|"]
    for radius, group in sorted(grouped(pilot, lambda r: r["radius"]).items()):
        ends = [r["checkpoints"][-1] for r in group]
        values = [average([last[k][1] for last in ends]) for k in ("effect_rms", "q")]
        values += [average([last[k] for last in ends]) for k in ("goal_error", "random_error")]
        text.append("| " + " | ".join((str(radius), str(len(group)), *map(number, values))) + " |")
    text.extend(["", "Q сравнивает прогноз причинной разности с прогнозом нулевого эффекта. "
                 "При радиусе 0,9 эффект на закрытом банке стал слишком мал для оценки Q. "
                 "Радиус 1,3 взят из номинальной конфигурации ТЗ. "
                 "Диагностика обучающих траекторий и результаты по каждому старту доступны в "
                 "[dynamics.json](pilot/dynamics.json) и [metrics.json](pilot/metrics.json).",
                 "", "## Основная серия примитивов", ""])
    comparison = main.get("paired")
    if comparison:
        count = len(comparison["seeds"])
        relative = comparison["relative_gain"]
        lower, upper = comparison["paired_gain_ci95"]
        text.extend([
            f"Доступно **{count} из 20** полных пар на общем банке из 256 независимых состояний на матрицу.",
            f"Средняя ошибка достижения цели составила **{number(comparison['adaptive_error'])}** "
            "при самостоятельном выборе опыта и "
            f"**{number(comparison['random_error'])}** при обучении на случайном фокусе. "
            f"Относительное снижение ошибки составило **{number(100 * relative) if relative is not None else '—'}%**. "
            "Парный 95%-й bootstrap-интервал разности ошибок контроля и поля "
            f"составил [{number(lower)}, {number(upper)}].",
            f"Средний Q₈ поздней адаптивной памяти равен **{number(comparison['q_h8_mean'])}**. "
            f"Q₈ выше нуля в **{comparison['q_h8_positive']} из {count}** запусков. "
            f"Ожидаемая ошибка случайного решения на этих же целях равна {number(comparison['random_choice_error'])}.",
            "",
        ])
        relative_ci = comparison.get("relative_gain_ci95")
        if relative_ci:
            text.extend([f"95%-й парный bootstrap-интервал относительного выигрыша составил "
                         f"[{number(100 * relative_ci[0])}%, {number(100 * relative_ci[1])}%].", ""])
        if (root / "main/paired.png").exists():
            text.extend(["![Q₈ и парная разность ошибок по начальным числам](main/paired.png)", ""])
        if count == 20:
            decision = "выполнен" if comparison["first_hypothesis_supported"] else "не выполнен"
            text.extend([f"Совместный критерий первой гипотезы **{decision}**. "
                         "Он требует положительного позднего Q₈, улучшения относительно ранней памяти, "
                         "превосходства над случайным решением и снижения ошибки минимум на 10% "
                         "относительно обучаемого случайного фокуса при положительной нижней границе интервала.", ""])
    else:
        text.extend(["Парные результаты ещё рассчитываются.", ""])
    if main.get("runs"):
        text.extend(["| Стратегия | Запуски | Средний Q₈ | Ошибка цели |",
                     "|---|---:|---:|---:|"])
        names = {"adaptive": "Адаптивный фокус", "random": "Случайный обучаемый фокус",
                 "frozen": "Случайный фокус без обучения прогноза", "donor": "Адаптивная траектория для контроля",
                 "replay": "Чужая последовательность действий", "progress": "Только прогресс",
                 "error": "Только высокая ошибка", "shuffled": "Переставленные исходы"}
        for name, rows in grouped(main["runs"], lambda r: "donor" if r["start"] else r["strategy"]).items():
            ends = [r["checkpoints"][-1] for r in rows]
            text.append(f"| {names[name]} | {len(rows)} | {number(average([p['q'][1] for p in ends]))} | "
                        f"{number(average([p['goal_error'] for p in ends]))} |")
        text.extend(["", "Индивидуальные записи включают пять контрольных точек, линейную модель "
                     "и отдельные измерения на продолжениях посещённых областей. "
                     "[Данные основной серии](main/metrics.json)" if (root / "main/metrics.json").exists()
                     else "", ""])
    text.extend(["## Композиция действий", ""])
    if pilot_composition.get("runs"):
        accepted = [a for arms in pilot_composition["runs"].values()
                    for a in arms["hierarchy"]["confirmations"]]
        text.append(f"В пилоте на 640 000 тактов внутренний фильтр допустил {len(accepted)} связок. "
                    f"На независимом банке подтвердились {sum(a['confirmed'] for a in accepted)}. "
                    "[Данные пилота композиции](composition-pilot/metrics.json)")
    if composition.get("runs"):
        arms = composition["runs"]
        complete = [v for v in arms.values()
                    if len(v) == 3 and all(a["ticks"] == 320000 for a in v.values())]
        confirmed = [sum(a["distinct"] for a in v["hierarchy"]["confirmations"]) for v in complete]
        nominated = sum(v["hierarchy"]["nominations"] for v in complete)
        internal = sum(len(v["hierarchy"]["confirmations"]) for v in complete)
        text.extend(["", f"Доступно **{len(complete)} из 20** стартов с тремя полностью выполненными стратегиями. "
                     f"Две или более различимые связки подтвердились в **{sum(x >= 2 for x in confirmed)}** стартах. "
                     f"Всего было {nominated} номинаций, {internal} внутренних допусков "
                     f"и {sum(confirmed)} различных независимых подтверждений.",
                     "", "| Стратегия | Ошибка при 4 планах | Ошибка при 16 планах | Ошибка при 64 планах | "
                     "Градиентные обновления, среднее | Оценки моделей, среднее |",
                     "|---|---:|---:|---:|---:|---:|"])
        for strategy, title in (("hierarchy", "Иерархия"), ("flat", "Плоский поиск"), ("dictionary", "Случайный словарь")):
            values = [trial[strategy] for trial in complete]
            errors = [average([v["curves"][str(size)]["error"] for v in values]) for size in (4, 16, 64)]
            costs = [average([v[key] for v in values]) for key in ("gradient_updates", "model_evaluations")]
            text.append("| " + " | ".join((title, *map(number, errors), *map(number, costs))) + " |")
        ci = composition["paired"]["gain_ci95"]
        if ci:
            text.extend(["", "Парный 95%-й интервал выигрыша иерархии относительно плоского поиска "
                         f"при 16 оценках на цель составил [{number(ci[0])}, {number(ci[1])}]."])
        if len(complete) == 20:
            decision = "выполнен" if composition["paired"]["composition_supported"] else "не выполнен"
            text.extend(["", f"Совместный критерий композиции **{decision}**."])
        text.extend(["", "Примитивная голова во второй фазе заморожена. Её сохранение обеспечено архитектурой. "
                     "Все три стратегии получают одинаковый бюджет реальных тактов. Число градиентных шагов "
                     "и оценок модели зависит от длительности выбранных планов и числа проб. "
                     "[Данные композиции](composition-main/metrics.json)"])
    if not pilot_composition and not composition:
        text.append("Оценка композиции ещё рассчитывается.")
    text.extend(["", "## Проверка памяти и пример", ""])
    example = next((entry["example"] for entry in audit if entry.get("example") and entry["learned"]["q"][1] is not None), None)
    if example:
        first, second = example["first"], example["second"]
        channel = int(np.argmax(np.abs(first["effect"])))
        text.extend([
            f"В запуске {example['seed']} действие {example['action']} сдвинуло канал {channel + 17} через восемь тактов.",
            "", "| Контекст | Приращение при холостом ходе | Приращение после действия | Разность | Прогноз разности |",
            "|---|---:|---:|---:|---:|",
        ])
        for label, values in (("Первый старт", first), ("Независимый близкий старт", second)):
            text.append("| " + " | ".join((label, *(number(values[k][channel])
                                                     for k in ("idle", "action", "effect", "estimated")))) + " |")
        text.extend(["", "Это отдельный пример из аудита. Оценка переносимости основана на полном закрытом банке."])
    if audit:
        text.extend(["", "Аудит включает повтор с исходными весами и перестановки памяти и адресов. "
                     + ("[Аудит основной серии](main/audit.json)" if (root / "main/audit.json").exists()
                        else "[Аудит пилота](pilot/audit.json)")])
    coverage = read(root, "main/coverage.json", [])
    if coverage:
        text.extend(["", "## Перенос между областями состояния", "",
                     "| Область проверочного банка | Q₈ исходного прогноза | Q₈ после нечётной проекции |",
                     "|---|---:|---:|"])
        labels = {"similar": "Косинус с конечным обучающим состоянием выше 0,8",
                  "opposite": "Косинус с конечным обучающим состоянием ниже −0,8",
                  "all": "Весь банк"}
        for region, label in labels.items():
            baseline = average([row["regions"][region]["q"] for row in coverage])
            projected = average([row["regions"][region]["q_with_odd_projection"] for row in coverage])
            text.append(f"| {label} | {number(baseline)} | {number(projected)} |")
        text.extend(["", "При одновременной смене знака компонент истинные приращения также меняют знак. "
                     "В дополнительной проверке использована половина разности прогнозов для исходного "
                     "и зеркального контекстов. Она улучшила средний результат на общем банке и ухудшила "
                     "его в близкой к обучению области. Это проверка переноса на сохранённых весах. "
                     "Основной критерий посчитан для исходного алгоритма. "
                     "[Данные диагностики](main/coverage.json)"])
    mirror = read(root, "main/mirror.json", {}).get("summary")
    if mirror:
        text.extend(["", "## Точные зеркальные пары", "",
                     f"На 20 сохранённых адаптивных моделях сравнили один и тот же план из x и −x. "
                     f"Поменяли знак всей истории наблюдений, сохранив историю действий. "
                     f"Максимальная абсолютная невязка истинных эффектов δ(x)+δ(−x) равна "
                     f"{number(mirror['truth_symmetry_max'])}. Средняя абсолютная невязка прогнозов равна "
                     f"{number(mirror['forecast_symmetry_mae'])}. Переобучение было отключено.",
                     "", "| Группа точных пар | Состояния | Q₈ сети | Энергия эффекта | Абсолютная ошибка сети | "
                     "Q₈ среднего наблюдаемого отклика | Q₈ среднего причинного эффекта |",
                     "|---|---:|---:|---:|---:|---:|---:|"])
        for side, title in (("oriented", "Обучающая ориентация"), ("mirrored", "Точное отражение")):
            for region, qualifier in (("all", "весь банк"), ("local", "близкая область")):
                row = mirror["groups"][side][region]
                net = row["network"]
                entries = (f"{title}, {qualifier}", str(row["states"]), number(net["q"]),
                           number(net["truth_energy"]), number(net["mae"]), number(row["observed_mean"]["q"]),
                           number(row["paired_training_mean"]["q"]))
                text.append("| " + " | ".join(entries) + " |")
        ci = mirror["groups"]["oriented"]["local"]["paired_training_mean"]["delta_q_network_ci95"]
        text.extend(["", "Энергия — средний квадрат нормы истинного эффекта по состояниям и действиям. "
                     "Абсолютная ошибка усреднена по выходным каналам в исходных единицах. "
                     "Первый простой ориентир использует средние реально наблюдавшиеся приращения по действиям "
                     "за вычетом среднего холостого приращения. Второй использует парные ветви только "
                     "из записанных обучающих состояний и оценивает один средний причинный эффект на действие.",
                     f"В близкой области интервал 95% для разности Q₈ сети и второго ориентира равен "
                     f"[{number(ci[0])}, {number(ci[1])}]. Поэтому высокий локальный Q₈ совместим со знанием "
                     "типичного причинного эффекта действия. [Результаты точных проб](main/mirror.json)"])
    plastic_pilot = read(root, "plastic-pilot/conservative/metrics.json", {})
    plastic_main = read(root, "plastic-main/metrics.json", {})
    if plastic_pilot:
        settings = plastic_pilot["protocol"]["selected"]
        text.extend(["", "## Пластичные связи поля", "",
                     "Поправка к ТЗ проверяет отдельный вопрос. В живом переходе работает W₀+P, "
                     "где P меняется по ошибке восстановления реально произошедшего шага из частичного состояния. "
                     "В проверочных ветвях обучаемый контроллер и градиентное обновление отключены. "
                     "Все операторы получают общие маски, действия и фиксированные цели.",
                     f"По консервативному пилоту зафиксированы шаг {number(settings['rate'])}, "
                     f"ограничение нормы строки {number(settings['row_cap'])} "
                     f"и {plastic_pilot['protocol']['real_ticks_per_seed']} реальных тактов на запуск.",
                     "", "| Серия | Горизонт | Снижение ошибки скрытых каналов | 95% ДИ | "
                     "Рост MSE на полном входе | Преимущество над перемешанными целями | 95% ДИ | Критерий |",
                     "|---|---:|---:|---:|---:|---:|---:|---|"])
        for label, outcome in (("Пилот", plastic_pilot), ("Основная серия", plastic_main)):
            if not outcome:
                continue
            means = outcome["fixed_origin_means"]
            intervals = outcome["fixed_origin_paired_ci95_by_horizon"]
            for i, horizon in enumerate(outcome["protocol"]["horizons"]):
                gain_ci = intervals["relative_gain"][i]
                shuffle_ci = intervals["advantage_over_shuffled_targets"][i]
                values = (label, str(horizon), f"{number(100 * means['relative_gain'][i])}%",
                          f"[{number(100 * gain_ci[0])}%, {number(100 * gain_ci[1])}%]",
                          number(means["full_input_harm"][i]),
                          number(means["advantage_over_shuffled_targets"][i]),
                          f"[{number(shuffle_ci[0])}, {number(shuffle_ci[1])}]",
                          "достигнут" if outcome["fixed_origin_gate_by_horizon"][i] else "ниже порога")
                text.append("| " + " | ".join(values) + " |")
        text.extend(["", "Критерий учитывает практический порог улучшения 5%, допустимый рост "
                     "нормированной MSE на полном входе 0,02 и преимущество над обучением на перемешанных "
                     "целях. Контроль с перестановкой связей, средний и линейный восстановители, отдельная "
                     "прогнозирующая сеть и результаты по источникам эталонов приведены в данных.",
                     "[Консервативный пилот](plastic-pilot/conservative/metrics.json)"
                     + (" · [Основная серия пластичности](plastic-main/metrics.json)" if plastic_main else "")])
        if plastic_main:
            rows = plastic_main["runs"]
            text.extend(["", f"В основной серии {len(rows)} парных стартов. На горизонте 8 "
                         "контроль с переставленными целями и контроль с переставленными связями уступили P. "
                         "Отдельные считыватели дали меньшую ошибку в этой задаче.",
                         "", "| Оператор или считыватель | MSE скрытых каналов через 8 тактов |",
                         "|---|---:|"])
            arms = (("fixed", "Фиксированная W₀"), ("plastic", "Пластичная W₀+P"),
                    ("shuffled_targets", "Перемешанные цели"), ("shuffled_links", "Переставленные связи"),
                    ("mean_reader", "Среднее продолжение"), ("linear_reader", "Линейный считыватель"),
                    ("fixed_network_reader", "Отдельный перцептрон при W₀"))
            for arm, label in arms:
                mse = average([row["masked_bank_sources"]["fixed_origin"]["arms"][arm]["masked"]["hidden_mse"][1]
                               for row in rows])
                text.append(f"| {label} | {number(mse)} |")
            ci = plastic_main["fixed_origin_paired_ci95_by_horizon"]["full_input_harm"][1]
            text.extend(["", f"95%-й интервал ухудшения на полном входе через восемь тактов "
                         f"составил [{number(ci[0])}, {number(ci[1])}] при допуске 0,02. "
                         "Получен измеримый навык восстановления для заданной маскировки и горизонта. "
                         "Его применение к накоплению нескольких навыков остаётся отдельной проверкой."])
    text.extend(["", "## Пределы измерений", "",
                 "Оба этапа проверяют конечный репертуар в 64 компонентах. "
                 "Условный эксперимент с 80 компонентами требует наблюдаемого насыщения подтверждённого репертуара "
                 "при сохраняющемся прогрессе на сложных пробах. "
                 "Протокол, команды и формат журнала описаны в [README](../README.md).", ""])
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, default=Path("results"), nargs="?")
    args = parser.parse_args()
    (args.root / "RESULTS.md").write_text(report(args.root))


if __name__ == "__main__":
    main()
