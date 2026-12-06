# Tox21: устойчивость seed и выбор калибровки

Выполнено 1 декабря2026. Сохранены первоначальные веса/результаты Tox21 v1.
Добавлены два обучения с фиксированными seed29/47, calibration-only selector
и равномерный ансамбль всех трёх seed. Test/внутренний heldout не использованы;
это продолжение работы на уже просмотренном development, не независимое
подтверждение превосходства. Новая acquisition-policy здесь не обучалась.

Протокол до запусков: `configs/hub/panel/followup_v2.json`.
Выполнено ровно два новых биологических network fit; seed11 использует старые
веса. Архитектура/данные/loss/optimizer те же, max30epochs/120секCPU на fit,
2threads. Сеть не выбирается по лучшему seed; ensemble использует11/29/47
с равными весами. Ансамбль не считается независимым четвёртым seed.

## Калибровка без выбора по validation

Каждый head рассматривает identity, temperature scaling и Platt. Три
GroupKFold-раздела только calibration, с разделением scaffold. Temperature
лежит в[0.25,4]; PlattC1/liblinear с неположительным slope заменяется identity.
При <50меток, <5каждого класса или <6групп применяется identity.

Изменение identity допускается, если минимум OOF Brier лучше хотя бы на1%
и верхняя граница описательного парного group-bootstrap95%интервала разницы
меньше0. Затем выбранный calibrator refit на всей calibration. Guard —
эвристика после выбора кандидата, не formal simultaneous/error/OOD guarantee.

`selection.json` с параметрами/решениями/hash записывается **до открытия
validation.parquet**. Только затем рассчитываются validation-метрики.
Отсутствующие метки исключаются, а не превращаются в negative.
Старый checkpoint каждого base был выбран на validation — поэтому весь
pipeline не называется validation-blind: отдельно изолирован выбор calibrator.

## Предсказания и размеры

Macro AUROC12head для raw сетей11/29/47:
**0.823910 / 0.829833 / 0.815844**.
Среднее **0.823196**, sample std между seed **0.007022**.
Это вариация трёх обучений на одной выборке, не доверительный интервал по данным.

Raw macro Brier: **0.054535 / 0.054348 / 0.054964**;
среднее0.054615, std0.000316.
После calibration-only selection: **0.054646 / 0.055199 / 0.055195**;
среднее0.055013, std0.000318. Новый guard уменьшил ухудшение относительно
безусловного Platt v1, но **не обогнал raw** на этом development.
Неудачные результаты сохраняются; автоматической замены исходных моделей нет.

Фиксированный равномерный ансамбль raw probabilities:

- Macro AUROC **0.830232**.
- Macro AUPRC **0.489625**.
- Macro Brier **0.053728**.
- **892836 нейросетевых параметров =3×297612**, без калибровки.

Исходная seed11 raw-сеть имела AUROC0.823910/Brier0.054535. У LogReg v1
AUROC0.810155/Brier0.053626: raw-ансамбль точечно лучше по ранжированию,
но всё ещё немного хуже LogReg по Brier. SOTA или выигрыш по всем метрикам
не заявляются, сильного внешнего Chemprop/DeepTox comparison ещё нет.

У ensemble после нового calibration selector Brier **0.054226**, хуже его
raw0.053728; AUROC тот же. Выбраны8identity/4Platt, temperature не прошла guard.
Это добавляет8обученных scalar-параметров: полный selected ensemble
**892844**, а не одна модель на298тысяч. Для single11 wrapper total297620;
raw-компаратор не использует эти calibrator parameters.

Raw ensemble доступен как отдельный predictor:
`artifacts/tox21_followup_v2/ensemble3_raw/report.json`.
Selected ensemble:
`artifacts/tox21_followup_v2/ensemble3/report.json`.
Оба режима явные; selected artifact не переписан posthoc в raw после просмотра
validation. Формат вывода сообщает число сетей и полный parameter count.

## Что обнаружено в данных

Крупнейшая scaffold-группа содержит:

- Train:85из3826молекул, **2.22%**.
- Calibration:1436из2191, **65.54%**.
- Validation:43из656, **6.55%**.

GroupKFold защищает от смешивания scaffold между fold, но не делает
распределения/веса групп одинаковыми. Эта концентрация — возможная причина
нестабильной калибровки, **не доказанная причинная связь**. Следующий
обоснованный calibration-эксперимент должен сравнить групповые веса/устойчивость
на calibration-only CV, с сохранением identity; менять split/weights по test нельзя.
Диагностика: `artifacts/tox21_followup_v2/group_concentration.json`.

## Влияние на выбор измерений

Все четыре selected predictor (11/29/47/ensemble) оценены на **тех же**28парах
пулов v1 с теми же private outcomes, budget12, шестью стратегиями и seed
для random20repeat. Пулы/метки не отбирались заново; train policy не менялся.
Raw-компаратор имеет predictor-метрики выше; его отдельный decision benchmark
в этом этапе не выполнялся. Нельзя приписывать selected decision results raw-режиму.

При assay_uncertainty и12запросах accuracy:
seed11 **97.7679%**, seed29 **98.6607%**, seed47 **97.7679%**,
selected ensemble **98.6607%**. Первоначальный v1 seed11+Platt также имел98.6607%:
максимальная точечная accuracy не улучшилась.

Selected ensemble имеет Brier профиля0.013324 против v1.013438;
парный28pool95%интервал разницы пересекает0 — устойчивый выигрыш не доказан.
Доля логически подтверждённых профилей выросла с24.1071%v1 до29.4643%,
+5.3571п.п., описательный интервал[+2.2321,+8.4821]п.п. Сравнение одновременно
меняет predictor/калибровку, поэтому прирост нельзя приписать одному ensemble.
Новая single11-калибровка даёт30.8036%coverage при более низкой point accuracy:
здесь сохраняется tradeoff, единого победителя нет.

Query-кривые0..12, все стратегии, парные интервалы и actions сохранены в
`benchmark_seed11`, `benchmark_seed29`, `benchmark_seed47`, `benchmark_ensemble3`.
В частности, результаты при4/8запросах не объявлены улучшенными после просмотра
кривой; изменения budget/целей требуют следующего протокола.

Точность системы включает раскрытые измерения. Logical certificate — следствие
any-active/all-measured-zero из recorded calls, не статистическая confidence
или clinical safety. Joint probability остаётся independent-head heuristic;
scalar-calibration не доказывает независимость/совместную калибровку.
Цены — simulated assay units, не реальные лабораторные деньги.

## Использование и воспроизведение

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python -m minimol.hub.panel_followup run data/processed/tox21_panel_v1 \
  --base11 artifacts/tox21_panel_v1/model \
  --reference artifacts/tox21_panel_v1/benchmark --out artifacts/tox21_followup_new
```

Команда не перезаписывает существующий run; новый запуск снова выполнит только
29/47, затем wrappers и frozen-pool comparisons. Raw predictor экспортируется
явно функцией `panel_raw_ensemble.export(ENSEMBLE_WRAPPER, NEW_OUT)`; не путайте
selected wrapper и raw inference. Исходные reviewed данные/веса нужны локально,
Git-рецепты сами не включают/не публикуют их.

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 .venv/bin/python -m minimol.hub.panel predict \
  artifacts/tox21_followup_v2/ensemble3_raw --input INPUT.jsonl --out artifacts/NEW.json
PYTHONPATH=src .venv/bin/python -m minimol.hub.panel_followup verify \
  artifacts/tox21_followup_v2/benchmark_ensemble3
```

JSONL input `{"id":"x","smiles":"CCO"}`. Общий `minimol.hub predict`
также маршрутизирует raw/selected schema. Registry `model_series_v6.json`:
21запись с плановыми/историческими моделями; current source catalog не менялся.
Новые интерфейсы сохраняют SHA кода, моделей, selected parameters и base reports;
изменение pinned source требует новой версии. Все данные/веса остаются в
ignored caches и LOCAL_USE, никакой публикации/GPU или original test-download.

Проверены: scaffold-isolated folds, controlled overconfidence correction,
rare-class identity fallback, seal-before-validation, base weights unchanged,
точное uniform averaging и полный parameter count; новые/старые runtime и
frozen replay проверяются отдельно. Итоговый receipt:
`artifacts/tox21_followup_v2/status.json`; JUnit `tests.xml` рядом.

Проверка реализации: **60 тестов PASS**, Ruff PASS. Raw macro-метрики повторно
рассчитаны через сохранённый inference на всех известных validation-метках.
Подтверждены21registry manifest, четыре frozen-pool replay, panel/hub CLI parity,
сохранность прежних Tox21 v1, RNA, AMES и multitask runtime.
