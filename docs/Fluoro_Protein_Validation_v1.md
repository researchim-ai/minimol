# Protein-level validation и устойчивая нормализация GFP-признаков

Новый development-эксперимент использует только50,400строк прежнего TRAIN двух
Somermeyer GFP proteins. Прежняя inner-validation5,516строк, cold Q8WTC7 и
Sarkisyan external не загружаются этими training/evaluation scripts.
Все сети обучены с нуля; прежний checkpoint не используется для инициализации.

## Протокол

Два whole-protein folds: train на одном белке, validation на другом, затем
наоборот. Три фиксированных seed11/29/47,600updates, batch2048, общая85,377parameter
MLP архитектура. Для одинакового seed batch sampling и начальные веса общие
между projection arms. Target — empirical-CDF rank только по fold-TRAIN scores;
validation Spearman считается относительно исходных raw phenotype scores.
Нет early stopping по fold validation: сохранены fixed-update final weights.

Первая конфигурация `configs/research/fluoro_protein_cv_v1.json` заранее содержит
три arms: старый TRAIN-zscore, physical и physical_no_reference.18fits.
Controls: fixed mutation count, Ridge alpha10 и ExtraTrees64. Их параметры
не подбирались по fold/cold scores. Выбор neural projection — по mean Spearman
двух folds и трёх seeds; это development selection, не подтверждение на test.

Physical projection нормирует substitution/position/local-context counts на число
замен, mutation count переводит в log1p(n)/log(513), length — в L/512,
close pairs — в долю от числа всех mutation pairs. Значения ограничены
теоретическими границами без fit mean/std. В no_reference ablation явный
reference-composition и length убраны, variant composition заменён разностью
variant−reference. Другие признаки всё ещё могут содержать protein information;
это не доказанная protein-identity invariant representation.

## Найден численный дефект

На точно постоянных TRAIN columns обычный NumPy float32 std после агрегирования
тысяч строк не всегда равен0. Для каждого fold обнаружено20–21constant features
со spurious std≥1e−6 — выше прежнего floor. Максимум около0.000437/0.000404.
Нормализация могла ошибочно делить разность нового protein context на этот малый
std, усиливая сдвиг. Это воспроизведено на TRAIN, независимо от внешних scores.

Добавлена отдельная заранее записанная конфигурация
`configs/research/fluoro_protein_cv_v2.json`: ещё6fits только с mean/std в float64,
последующим float32 хранением и тем же floor. На постоянных признаках std теперь
точно0до floor. Controls не переобучаются: используются прежние pinned fold
predictions. Исходные helper/model/normalization files и результаты не переписаны.
Это versioned fix в `fluoro_projection_v2.py`, не молчаливое изменение старых весов.

## Результат всех arms

Mean Spearman по двум белкам и трём seed:

- Старый float32 TRAIN-zscore: **−0.119922**.
- TRAIN mean/std float64: **0.226126**.
- Physical: **0.289395**.
- Physical_no_reference: **0.288269**.

Контрольные mean Spearman по двум folds:

- ExtraTrees: **0.423348**.
- Negative mutation count: **0.378695**.
- Ridge: **0.278004**.

Physical выбирается среди neural projections. Она немного выше Ridge, но
**ниже ExtraTrees и count baseline**. Исправление статистик полезно и воспроизводимо,
однако перенос остаётся нерешённым. Ни новая полная двухбелковая release model,
ни внешняя повторная оценка не запускаются автоматически по этим результатам.
Нельзя заявлять, что изменённый рецепт уже улучшил Sarkisyan/cold metrics.

У physical все шесть fold/seed scores лежат примерно0.274–0.307; старый zscore
лежит примерно−0.346–0.310. Это описание этих development fits, не доверительный
интервал по будущим белкам. Всего два белка; три seeds не превращаются в шесть
независимых биологических объектов. Исследование остаётся внутри GFP-family и
одной исходной работы. Float64 arm добавлен после TRAIN numerical audit, поэтому
это последовательный development, не полностью слепой четырёхвариантный benchmark.

## Проверки

Все24neural prediction caches независимо пересчитаны через rankdata/correlation;
контрольные метрики также совпали. Веса и сохранённая projection каждого fit
восстановлены и проверены на32heldout rows на CPU. Для изменённых projections
max CPU/CUDA error≤3.58e−7. Старый ill-conditioned zscore выдаёт scores до≈328:
его max absolute replay error1.22e−4 удовлетворяет относительному rtol1e−5.
Первоначальный абсолютный1e−5check его отверг; initial verifier/error и последующая
диагностика сохранены. Для новых projections абсолютный критерий не ослаблялся.
Это численная parity, а не новый biological quality result.

16релевантных тестов проверяют theoretical bounds, reference ablation,
TRAIN-only statistics, отсутствие искусственной variance у constant columns,
feature/QC contracts и прежние external locks. Ruff прошёл.
Артефакты: `artifacts/fluoro_protein_cv_v1/`,
`artifacts/fluoro_protein_cv_v2/run/`, `numerical_audit.json`, `verification.json`
и `execution_report.json` в последнем родительском каталоге.

## Воспроизведение

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/train_fluoro_protein_cv_v1.py
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/train_fluoro_protein_cv_v2.py
PYTHONPATH=src .venv/bin/python scripts/check_fluoro_protein_cv_v1.py
```

Существующие output directories сохраняются. Для нового воспроизведения нужна
своя копия протокола с новым output и зафиксированными code/input pins; не
перезаписывать текущие результаты. Fixed suite budgets:≤300s на каждую suite,
≤30s наfit. В текущем запуске18fits/controls заняли≈24.73s, дополнительные6fits
≈4.71s. Это время данной машины, не гарантированный benchmark throughput.

Следующий этап требует дополнительных measured training proteins и нового
заранее фиксированного holdout. Выбирать representation/objective следует по
protein-level development и count-conditional ranking. Увеличение параметров,
добавление новых seeds или tuning на уже consumed external datasets не заменяет
разнообразие белков. Существующая собственная RNA/CYP/Solv/GB1 серия не меняется.
