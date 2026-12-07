# Practical Wavefield

[English](README.md)

Practical Wavefield — исследовательский проект по моделированию волновых вычислений. В нём собраны пространственная волновая сеть с локальной пластичностью, гамильтоново эхо на CUDA, когерентные фазовые приёмники и рекуррентная ассоциативная память. В репозитории находятся исходники, обученные чекпойнты, сырые результаты и отчёты. Результаты получены в численных симуляциях и экспериментах с наборами данных.

## Быстрый запуск

Из корня репозитория, с Python 3.10 или новее:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install './practical_wave/wavefield_release[spatial]'
cd practical_wave/wavefield_release
python -m unittest discover -s tests
```

Набор тестов включает проверки на CPU. Чтобы включить тесты CUDA, задайте `WAVEFIELD_TEST_CUDA=1`. Для GPU-бенчмарков нужен PyTorch с поддержкой CUDA. Для компиляции ядер приёмника и эха нужен `nvcc`. Опубликованные эксперименты проверены на Tesla P40.

## Основные эксперименты

| Эксперимент | Результат | Материалы |
| --- | --- | --- |
| **Zoology MQAR** | На 32 ассоциациях при 3 984 байтах рекуррентного состояния комплексная дельта набрала 90,82%, а DeltaNet с тем же интерфейсом — 95,58%. Критерий половины состояния не пройден. | [Отчёт](practical_wave/reports/STANDARD_MQAR.md) · [Сырые результаты](practical_wave/wavefield_release/results/mqar/standard.json) |
| **Когерентный фазовый приёмник** | На синтетической задаче двух датчиков при 0 дБ интерференция дала 98,61%, считывание только мощности — 14,17%. Обучаемая GCC дала 98,63%. | [Отчёт](practical_wave/reports/PHASE_RECEIVER.md) · [Сырые результаты](practical_wave/wavefield_release/results/receiver/gpu.json) |
| **Пространственная сеть для речи** | На чистых записях незнакомых дикторов поле со 170 параметрами получило 40,22%, GRU со 150 параметрами — 30,44%. Более крупные цифровые модели показали более высокую точность. | [Протокол и команды](practical_wave/wavefield_release/README.ru.md) · [Результаты](practical_wave/wavefield_release/results/spatial/comparison.json) |

Также доступны исследования [волновой памяти](practical_wave/reports/MEMORY.md), [маршрутизации по контексту](practical_wave/reports/CONTENT_ROUTING.md), [фазовых линз](practical_wave/reports/PHASE_LENS.md), [ёмкости и защищённой записи](practical_wave/reports/RESIDUAL_MEMORY.md), [гамильтонова эха](WAVE_ECHO_REPORT.md) и [моделирования RF-усилителей](practical_wave/README.md).

## Структура репозитория

- [`practical_wave/wavefield_release/`](practical_wave/wavefield_release) содержит устанавливаемый пакет, тесты, последние чекпойнты и сырые результаты. [Документация пакета](practical_wave/wavefield_release/README.ru.md) содержит команды воспроизведения.
- [`practical_wave/`](practical_wave) содержит ранние прикладные эксперименты, отчёты и результаты.
- [`field/`](field) содержит исходную пространственную решётку и код волновой симуляции, используемый в ранних опытах.

Загрузчик речевого набора скачивает архив Free Spoken Digit Dataset с закреплённой версией и проверяет контрольную сумму. Ранние RF-эксперименты используют записи OpenDPD, перечисленные в их README. Сырые наборы данных и результаты локальной компиляции хранятся вне репозитория.
