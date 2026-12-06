# Собственные модели Minimol-Reg

Основная линия проекта — собственные архитектуры и checkpoints. Опубликованный
Malinois служит внешним сравнением. Он не входит в граф ни одной модели ниже.
История предыдущего transfer сохраняется: это не заявление об обучении всех
весов с нуля. Исследовательский локальный режим, контекст публичного MPRA.

## Standard: 3 703 733 параметра

Два наших encoder и фиксированное среднее их ответов. Сохранённая версия теперь
упакована в **один файл**:

- Checkpoint: `artifacts/reg_own_standard_export_v1/model.pt`.
- SHA256: `6bc88d8c0fd0cd7799a02964337a406be8bafd9876f98db969249b5b12012ad0`.
- Manifest: `configs/models/reg_own_standard_v1.json`.
- Загрузчик: `minimol.reg_own_standard_runtime.load_own_standard`.

Это эквивалентный экспорт предыдущей модели: предсказания совпали точно на
проверке трёх ДНК разной длины. Новый прирост качества ему не приписывается.
Для inference больше не нужны исходные два component-checkpoint, опубликованная
модель или отдельный файл reporter-констант: наши веса и контекст внутри файла.

Пример JSONL: `{"id":"example","sequence":"ACGTNACGT"}`.

```bash
PYTHONPATH=src .venv/bin/python scripts/predict_reg_own.py \
  --checkpoint artifacts/reg_own_standard_export_v1/model.pt \
  --sha256 6bc88d8c0fd0cd7799a02964337a406be8bafd9876f98db969249b5b12012ad0 \
  --input input.jsonl --out artifacts/own_predictions.jsonl --device cpu
```

Выход — три числовые активности K562/HepG2/SK-N-SH в raw log2FC. Это не
нативные вероятности. CLI принимает 1..200 символов ACGTN, без усечения;
результаты бенчмарка относятся к данным конкретного reporter-эксперимента,
а не к любым последовательностям или клеточным типам. Три прохода модели,
два направления целого reporter-конструкта и одна native-вставка.

Завершённое сравнение на 62 582 общих test-последовательностях:
MAE **0,34057 против 0,34544** у опубликованного Malinois, ниже на **1,41%**;
RMSE **0,52375 против 0,51873**, хуже. Параметров примерно на **9,82% меньше**.
Полный источник: `artifacts/reg_own_ensemble_benchmark_v1/report.json`.
Публичный test уже использовался в проекте, это не независимый финальный holdout.

## Compact: 2 053 540 параметров

Сохранённый компактный EncoderMix20, также самостоятельный checkpoint:

- Manifest: `configs/models/reg_lowrank_branch_research_v1.json`.
- Checkpoint: `artifacts/reg_lowrank_branch_v1/candidate.pt`.
- SHA256: `ce097f1c9be009fc109e1a296c1810236200503ef4f284a92995f384d6010cb3`.
- CLI: `scripts/predict_reg_folded.py`, те же аргументы checkpoint/sha256/input/out.

MAE на общем публичном test **0,34352 против 0,34544**, численно ниже на0,55%,
но CI95разницы включает ноль; RMSEхуже. Source reports фиксируют точные backend
настройки каждого сравнения. Вдвое меньше параметров не означает автоматически
вдвое быстрее. Источник: `artifacts/reg_encoder_mix20_benchmark_v1/report.json`.

## Что не является нашей самостоятельной моделью

Смесь7,81M включает опубликованный Malinois. Её4,74%приростаMAE — результат
этого отдельного состава, не наших Standard/Compact. Сохранена только как
архивное сравнение, не основной продукт и не training-target по умолчанию.

## Новые собственные кандидаты

Own cross-feature fusion3,730,712параметров реализован, но frozen-feature вариант
не прошёл validation; исходные веса не заменены. Отдельный jointly-trained
кандидат обновлял обе наши ветки на экспериментальных train-метках без Malinois,
но также не прошёл критерии: validation MAE0,37777 против исходной0,37486.
Он не заменяет сохранённую модель; результат в docs/Reg_Own_Joint_Result.md.
Статусы и критерии — в `AGENT_TASK.md` и соответствующих result/protocol документах.
Нельзя выдавать программно корректный или эквивалентный экспорт за прирост качества.
