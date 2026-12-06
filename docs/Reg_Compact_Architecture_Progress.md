# Компактная модель: новое улучшение MAE, ограничения и следующий шаг

Получен новый research-кандидат **2,039,033 параметра** с validation MAE
**0.3843357942** против прежних **0.3861807105**. Ошибка уменьшилась на0.478%,
MAE улучшилась в каждой клеточной линии. Malinois на той же validation имеет
0.3818242143: мы ещё хуже на0.658%, хотя сократили прежний абсолютный разрыв
примерно на42%. Новый кандидат в2.014раза меньше Malinois4,107,183.

**Release/continuation guard не пройден**: ошибка на сильных сигналах и RMSE
ухудшились. Это наблюдаемый выигрыш одной validation-метрики, не победа над
Malinois и не независимое подтверждение качества.

## Что реализовано и обучено

Все обучения используют627661train и58811validation из существующего corrected
public-author cache, один seed. Исторический private train Malinois не считается
точно восстановленным. Новых измеренных данных здесь нет.

1. **Дистилляция на train-соседствах.** Созданы627661уникальных1%SNV-вариантов,
   исключены exact/RC совпадения с train/validation/test inputs. Учитель — наш
   фиксированный ансамбль, предсказания явно surrogate. Половина student-входов
   заменяется соседками; реальные метки на них не переносятся. Получено0.38586180,
   улучшение к прежнему student всего0.083%: NO_GO. Есть небольшое улучшение
   validation teacher-fit0.03280→0.03119, недостаточное для качественного перехода.
2. **Новая двухветочная архитектура.** Сохранён замороженный1.884MConstructReg.
   Из второго участника ансамбля перенесены обученные stem/первый GatedBlock/
   attention pool. Четыре positional bins дают576признаков; residual MLP576→32→3
   добавляет поправку к исходному прогнозу. Zero-init сохраняет исходный прогноз;
   весь baseline остаётся заморожен. Deployment включает **все2,039,033** параметра,
   включая frozen; в первом этапе учатся18,563.
3. **KD и measured-MAE в одной архитектуре.** Два одинаковых20-epoch readout
   обучения на полном train с одинаковыми признаками/init/seed/LR/schedule:
   teacher-MSE+.1measuredHuber дал0.38436980, только measured-MAE дал0.38433579.
   Результаты практически одинаковы. Это не независимые fresh backbone seeds.

Сравнение выявляет эффект связки «перенесённые признаки + обученный корректор».
Изолированная роль именно donor-признаков относительно дополнительной головы
на прогнозах/признаках самого baseline ещё не установлена.

На трёх клетках новый measured-MAE кандидат:

- K562:0.39018081 против прежних0.39298021.
- HepG2:0.35652759 против0.35791382.
- SK-N-SH:0.40629898 против0.40764810.

## Где качество всё ещё не устраивает

Срезы по **реальной** максимальной активности (используются для оценки, не как
доступный модели признак):

- weak MAE0.24377556 против0.25136516 — лучше.
- moderate0.37801768 против0.37947349 — лучше.
- strong0.76543713 против0.75302644 — **хуже на1.65%**.

На matched validation дополнительные macro-метрики:

- RMSE: новый0.58226994, прежний0.58129633, Malinois0.56956707.
- Pearson:0.90518041 /0.90536410 /0.91051779 соответственно.
- Spearman:0.84508173 /0.84547936 /0.85379602 соответственно.

KD-вариант немного лучше на strong (0.76140569), но тоже не проходит guard.
Поэтому проблема не объясняется исключительно копированием teacher-ошибок:
measured-MAE контроль ухудшает strong ещё больше. Однократный фиксированный
gate «если max baseline prediction>=2, отключить коррекцию» также не помог:
MAE0.38494986, strong0.75945135. Вариант отброшен, порог не перебирался.

Locus-bootstrap для нового measured-MAE против старого compact даёт разницу
MAE[-0.00255439,-0.00119751]. Интервал описательный: он не корректирует многократную
адаптивную разработку на этой validation и не заменяет независимую проверку.

## Следующая конкретная архитектурная гипотеза

Текущий корректор r(Bprefix(x)) не получает сам прогноз A(x), хотя учится
поправлять именно A(x). Добавлена CPU-реализация
`src/minimol/models/construct_conditioned_prefix.py`:

```text
hidden = W_features * Bprefix(x) + W_context * A(x) + bias
prediction = A(x) + W_output * GELU(hidden)
```

W_context имеет3×32=**96параметров**, начинается с нулей. Получается
**2,039,129параметров**; текущие прогнозы сохраняются точно на CPU при инициализации.
Контекстная поправка может учитывать, что исходная сеть уже предсказывает сильную
активность. Это гипотеза, **модель ещё не обучена**. Проверены число параметров,
initialization parity, замороженные trunk и конечный ненулевой gradient в context.

Следующий короткий протокол: один фиксированный conditioned readout и простой
baseline-only readout на A(x), одинаковые measured-label training/settings;
reuse одной feature cache, без повторного полного GPU forward для каждой головы.
Проверять одновременно macroMAE, strong/RMSE/rank и teacher-fit. Если дешёвый
baseline-only readout даёт тот же выигрыш, donor-ветка не оправдана. Если conditioned
вариант не помогает strong, дальше нужен пересмотр более глубоких признаков,
регуляризации и данных, а не автоматический sweep thresholds/LR/width.

## Воспроизводимость и расходы

Три GPU0 stages:716.137830826+155.642911761+154.951552018=**1026.732294605s**
(17.11min выполнения) в общем cap1200s. Остаток173.267705395s; консервативный
профиль следующего полного feature/run требует252.64s, поэтому четвёртое обучение
не запускалось и бюджет не сбрасывался. Новых часов/GPU1/публикации не было.

Проверены input/command/output receipts и вложенные hashes всех трёх runs,
включая surrogate cache.19CPUtestsPASS/RuffPASS. Test-метки и test-метрики здесь
не читались; только исходные test DNA в первом сценарии служили denylist.
Финальный compact-checkpoint не оценивался на public test.

Артефакты:

- `artifacts/reg_compact_progress_v1/verified_summary.json` — статус/бюджет/сводка.
- `artifacts/reg_compact_progress_v1/validation_metrics.json` — matched metrics.
- `artifacts/reg_construct_prefix_supervised_v1/report.json` — лучший macroMAE.
- `artifacts/reg_construct_prefix_v1/report.json` — matched KD-контроль.
- `artifacts/reg_construct_neighborhood_v1/report.json` — augmented pilot.

## Локальный inference нового research-кандидата

Manifest: `configs/models/reg_prefix_research_v1.json`. Checkpoint содержит все
веса base и donor-prefix: исходный3.70Mансамбль для запуска не требуется.
CLI читает JSONL с `{id,sequence}`, возвращает raw log2FC для3знакомых клеток.
Это не вероятность успеха и не универсальная оценка для любых assays/organisms.

```bash
PYTHONPATH=src .venv/bin/python scripts/predict_reg_prefix.py \
  --input my_sequences.jsonl --out artifacts/my_prefix_predictions.jsonl \
  --device cpu --batch-size 128
```

Реальные pinned weights проверены CPU smoke на3входах: single-vs-batch maxdelta
9.536743e-7. Это проверка runtime, не дополнительный biological benchmark.
Сырые/производные данные, weights и predictions остаются ignored/LOCAL_USE;
публичный релиз модели не готов и не выполнялся.
