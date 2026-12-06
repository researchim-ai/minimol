# Tox21: измеренная панель и выбор assay

Выполнено 1 декабря2026. Подключён точный официальный training-архив Tox21,
обучен новый компактный12-head predictor и выполнен benchmark выбора пары
«молекула+assay». Теперь у проекта есть рабочий пример совместно измеренной
панели, которой не хватало в прежней четырёхзадачной сборке.

Это development-пилот одного seed. Исходные challenge test/final не скачивались;
официальный leaderboard и клиническая токсичность не оцениваются. Новый
acquisition-RL здесь не обучался: сравниваются аналитические стратегии на
замороженном обученном predictor. Новизна научного метода не заявляется.

## Источник и права

[Официальная страница](https://tripod.nih.gov/tox21/challenge/data.jsp),
training-only archive2627177bytes:
SHA256 `024a3ae2690bcd4a593e6e0b10b455470b9bcb1d8f299dd36f220a250181517b`.
В архиве один файл `tox21_10k_data_all.sdf`; unpack на файловую систему не нужен.
Download ограничен точным размером/SHA, неудачный partial удаляется; expanded
ZIP size и точный список members проверяются. Коннектор повторно скачал файл
с тем же SHA; test/final URL в загрузчике отсутствуют.

Источник `nih.tox21_training2014` прошёл узкий review на LOCAL_USE по публичной
публикации training data и общим NIH terms с оговоркой third-party rights.
Атрибуция: `LICENSES/Tox21_Training_Panel_Attribution.md`. Это не CC0 и не
разрешение на коммерческую публикацию данных/весов. Общие discovery-карточки
`nih.tox21_panel` и `epa.toxcast_panel` остались REVIEW_REQUIRED. Данные и веса
не публиковались и находятся в ignored cache. Код и веса авторов других моделей не импортированы.

## Подготовка данных

Из11764SDF-записей3не распарсились,675исключены текущим molecular QC
(неподдерживаемые структуры/смеси/элементы/размер). Область применения не включает
эти исключённые соединения. RDKit также сообщил несколько предупреждений
о неоднозначной стереохимии; безупречная исходная структурная аннотация не заявляется.

11086допустимых source-записей объединены в7363канонических молекулы. Удалено
3723избыточных source-строки при объединении разных/повторных assay; оригинальные
sample names и номера строк сохранены. **546конфликтующих molecule/assay ячеек**
помечены неизвестными, без mean/vote/обнуления. Missing и nonbinary/inconclusive
не становятся inactive. Ноль остаётся полноценной наблюдаемой меткой.

Общий scaffold hash seed11 назначает65/15/10/10процентов hash-buckets
train/calibration/validation/heldout. Из-за размеров scaffold-групп доли молекул
не обязаны совпадать с этими процентами. Ациклический fallback — точная идентичность;
это не гарантия разделения всех химически близких пар.

- Train:3826молекул,2517scaffold-групп,37793наблюдаемые метки.
- Calibration:2191молекула,531группа,22199меток.
- Validation:656молекул,404группы,6294метки.
- Внутренний heldout:690молекул, не материализован и не scored.

Это наше разбиение **внутри original training**, не official challenge split,
MoleculeNet split или HF-вариант с добавленными данными. Ingestion видит все
исходные training labels для QC/агрегатного аудита; внутренний heldout поэтому
не называется никогда не просмотренным источником. Fit читает только train,
selection — validation, Platt-fit — calibration. Исходные test/final не нужны.

Сборка: `data/processed/tox21_panel_v1`. Повторный build по git-рецепту дал
**тот же assembly identity и hashes файлов**. Рецепт:
`configs/hub/recipes/tox21_training_panel_v1.json`; исходные байты, reviewed Source,
seed и код нормализации закреплены. Metadata Source catalog теперь
`sources_v5.json`,37позиций; старые36карточек сохранены.

## Predictor

Свежая Morgan1024→256→128→12сеть, LayerNorm/SiLU/dropout0.2,
**297612параметров**, без старых весов/чужих encoders и других обучающих источников.
Masked BCE по наблюдаемым ячейкам, equal-head loss, AdamW lr0.001/wd0.01,
batch256. Один seed11, до30эпох/120секCPU, min10/patience6.
Выполнено14полных эпох, лучший checkpoint8. Калибровка — отдельный Platt по
каждому assay на calibration; модель при этом не дообучается.

Средний AUROC12head на validation:

- Сеть: **0.823910**.
- Сеть после Platt: **0.823910**; монотонная калибровка не меняет ранжирование здесь.
- Фиксированные LogReg C1 на том же train: **0.810155**.

Macro Brier, меньше лучше:

- Raw-сеть: **0.054535**.
- Platt-сеть: **0.059119** — **хуже**, калибровка не подтвердила пользу.
- LogReg: **0.053626**, точечно лучше сети по этой метрике.

Не заявляется выигрыш по всем метрикам или над DeepTox/Chemprop.
Общий AUROC — описательное macro-усреднение; отдельные head имеют разные
число меток/частоты положительного класса. Validation использовалась для
checkpoint selection, поэтому это не независимый test. Benchmark ниже сохраняет
заранее выбранный calibrated predictor; после просмотра результата он не заменён
на raw ради улучшения чисел. Необходим отдельный следующий calibration-эксперимент.

Отчёт,12LogReg-контролей, raw/calibrated прогнозы и веса:
`artifacts/tox21_panel_v1/model/report.json`. Проверены native reload и одинаковый
результат panel CLI/hub CLI. Версии кода, весов и calibration.joblib проверяются
по SHA256 перед inference. Значения — assay probabilities, не clinical risk.

## Среда: что измерять следующим

Задан профиль **any-active** по SR-ARE, SR-MMP, SR-p53. Он равен OR трёх
наблюдаемых бинарных assay calls; это вычисленный профиль, не новая измеренная
клиническая переменная и не одновременный опыт в одной клетке/условии.

На validation327молекул имеют все три измерения,225scaffold-групп. По hash,
без просмотра значений, выбран один представитель группы;224молекулы образовали
**28независимых пулов по8**, один scaffold остался вне полного пула. Это subset
с complete labels, с возможным availability selection bias; результат не переносится
автоматически на все частично измеренные молекулы.

Action: query(candidate_id,assay). Каждый assay стоит1simulated unit;
budget12на пул, полное измерение8×3=24units. Это условная цена, не деньги и
не доказанная стоимость/экономия настоящей лаборатории.

Публичное observation содержит frozen probabilities, уже раскрытые assay calls,
оставшийся бюджет и допустимые actions. Скрытые исходы и host-score в strategy
не поступают. Duplicate/unknown/unaffordable и запросы уже логически решённого
профиля отклоняются. Публичные задания/приватные исходы разнесены; training loader
отвергает validation до чтения private. Python host доверенный, не sandbox
для произвольного кода.

Сравнены random20repeats, fixed_order, assay_uncertainty, frozen_information,
adaptive profile_information и greedy_certification. Стратегии получают одинаковые
пулы, замороженный predictor и budget. Есть query-кривые0..12, latency,
confusion counts, Brier и доля логически подтверждённых профилей.
Decision latency не включает общий предварительный расчёт predictor/структурных
признаков и загрузку данных; end-to-end computational superiority не заявляется.

При12из24запросов точность **системы с полученными измерениями**:

- Random: **92.9911%**.
- Fixed order: **91.9643%**.
- Assay uncertainty: **98.6607%** — лучшая точечная accuracy в этом пилоте.
- Frozen information: **97.7679%**.
- Adaptive profile information: **97.7679%**.
- Greedy certification: **97.7679%**.

Без измерений predictor даёт83.0357%, majority-class control по train-prevalence —
81.6964%. Положительных профилей18.3036%; accuracy должна рассматриваться вместе
с false-active/false-inactive и покрытием, не как доказательство решённой задачи.

Adaptive information относительно random: +4.7768п.п. accuracy,
описательный парный95%pool-bootstrap интервал[+2.5670,+7.0776]п.п.;
разница Brier−0.037482, интервал[−0.055204,−0.021818]. Это условный development
одного fitted predictor; adaptive не превзошла простую assay_uncertainty.
Все стратегии используют12запросов в этих пулах; SOTA/обученная policy не заявляются.

Есть важный компромисс. Стратегия uncertainty имеет98.66%точность point guesses,
но только24.11%профилей логически подтверждены раскрытыми данными. Fixed order
подтверждает53.125% при более слабых point guesses. «Подтверждён» означает
найден хотя бы одинactive либо измерены все триinactive; это логическое
следствие recorded calls, **не статистически калиброванная уверенность** и
не сертификат безопасности. Остальные профили можно отложить, а point guesses
показаны как отдельная аналитическая оценка.

Вероятность any-active считается независимым произведением по head с обновлением
наблюдёнными calls. Это эвристика: отдельный Platt не калибрует совместный профиль
и не доказывает независимость assay. На такой вероятности не строится formal
confidence/clinical claim. Следующие эксперименты должны проверить зависимости
между assay, error/deferral coverage и качество calibration.

Отчёт `artifacts/tox21_panel_v1/benchmark/report.json`, pool/private manifests,
episodes/actions и checksum replay рядом.

## Использование

Протокол до benchmark: `configs/hub/panel/pilot_v1.json`. После установки есть
`minimol-panel`; без переустановки запускайте модуль из корня проекта.
Выбирайте новые output paths, существующие не перезаписываются.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub.panel fetch \
  --out data/raw/tox21_rebuild
PYTHONPATH=src .venv/bin/python -m minimol.hub.panel build \
  --archive data/raw/tox21_rebuild/official_training.zip --out data/processed/tox21_rebuild
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m minimol.hub.panel train data/processed/tox21_rebuild \
  --out artifacts/tox21_rebuild/model --epochs 30 --seconds 120
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m minimol.hub.panel benchmark data/processed/tox21_rebuild \
  --predictor artifacts/tox21_rebuild/model --out artifacts/tox21_rebuild/benchmark
PYTHONPATH=src .venv/bin/python -m minimol.hub.panel verify-replay \
  artifacts/tox21_rebuild/benchmark
```

Git-рецепт ожидает исходный relative cache path, его можно воспроизвести после
fetch в `data/raw/tox21_panel_v1`; если путь иной, используйте прямой panel build
либо новый lock+recipe. Общие hub fetch/lock/recipe/build/verify/profile/predict
понимают panel-adapter. `predict RUN --input ... --out ...` принимает JSONL
`{"id":"x","smiles":"CCO"}`, возвращает12probabilities и явную семантику.
Registry `model_series_v5.json` содержит19записей, включая плановые семейства.

## Проверки и следующий этап

56тестов PASS/Ruff PASS: SDF/partial ZIP, missing/zero/conflict, отсутствие
unqueried leakage, budgets/certification, fresh fit+calibration+reload,
bundle split firewall и frozen replay, прежние Hub/Studio/RNA-контракты.
Реальный connector повторно проверил full SHA, recipe дал идентичный build.
Receipt `artifacts/tox21_panel_v1/status.json`, JUnit `tests.xml` рядом.

Далее: independent calibration/identity ablation без выбора по test;
несколько fixed seed, сильный внешний predictor-контроль и проверка профилей
при одинаковых error/coverage/measurement budgets. Новый acquisition-agent
имеет смысл учить, когда сформулирован полезный компромисс accuracy/deferral/cost
и проверен выигрыш над uncertainty/information/certification controls.
Измерения исходного test/final и публичный релиз требуют отдельного протокола.
