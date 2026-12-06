# Minimol-B3DB: первый полный цикл компактных кандидатов

Статус: локальный исследовательский кандидат, не подтверждённый релиз и не SOTA.
Обучены восемь screening-моделей и третий seed выбранной архитектуры.
Контроли, отрицательная статистическая проверка и все веса сохранены.

## Источник и задача

Author B3DB commit `75dab1cc607bb7a03f3de5c576cffd223e767844`, явное CC0 для
материалов и данных. Условия и pins: `LICENSES/B3DB_Release_Source_Review_v1.md`.
Предсказываем BBB+/BBB-; дополнительная голова предсказывает logBB. Это не
клиническая вероятность проникновения и не универсальная ADMET-модель.
Не использованы веса или численные labels прежнего TDC BBB для обучения.
Его SMILES использованы только для исключения пересечений в новом holdout.
Наличие CC0 у источника не является blanket clearance всего репозитория.

## Общий split и ограничения независимости

До декодирования outcomes роли назначены общим семействам classification/logBB.
Семейства объединяют canonical identity, connectivity без stereo, непустой Murcko
scaffold и общие CID; таким образом, метки одной структуры не попадают в TRAIN
одной головы и holdout другой. Два невалидных исходных SMILES исключены явно.
Максимум 256 атомов; после QC не менялись split seed и правила eligibility.

- TRAIN: 5 270 структур, 5 250 classification labels, 621 logBB.
- Validation: 959 структур, 956 classification labels, 150 logBB.
- Chemistry holdout: 472 структуры, 471 classification labels, 91 logBB.
- Reserved: 1 137 структур основной classification/regression, чьи семейства
  связаны с author external175. Это **не** 1 137 external measurements.
  Outcomes самой external175 не декодировались и не оценивались.

Каждый член holdout-семейства не совпадает с прежним BBB по exact identity,
connectivity и непустому scaffold и имеет Morgan2048 Tanimoto <0.8 к нему.
Порог 0.8 относится к прежнему BBB, не ко всем новым TRAIN-аналогам.
Внутри нового набора TRAIN/validation/holdout разделены по семействам.
References пересекаются: study-independent cohort не получен. Confidence group
не использована как study ID. Builder читал labels для QC состава; это не blind lab test.

## Зафиксированный screen

`configs/research/b3db_screen_v1.json`: count-Morgan2048 radius2/chirality,
log1p counts и восемь дескрипторов против собственной directed message-passing
сети со stereo/bond features, mean/attention pooling и descriptor readout.
Размеры MLP 271 682 / 979 266; DMPNN 381 891 / 1 175 491 параметров.
Два seed 11/29, AdamW lr0.001, weight decay0.0001, batch64,
masked BCE +0.2 masked MSE для стандартизованного на TRAIN logBB.
Дескрипторы стандартизованы только на TRAIN, clip ±10.
Не утверждаем архитектурную причинность: NN совместно используют class/logBB,
а binary controls обучены только classification.

Максимум 120 эпох /90 секунд на fit; early stopping по validation AUROC после
минимум 15 эпох с patience10; минимум 5 полных эпох для eligibility.
Отбор по средней validation AUROC двух seed, фиксированный порядок для ties.
Равное ограничение времени не означает равную сходимость или число updates.
Фактически восемь fits заняли суммарно 74.54 секунд, все прошли eligibility.
Третий заранее заданный seed47 выбранной архитектуры — 24.64 секунды,
лимит180секунд; архитектуру и правила после него не меняли.

Validation mean AUROC: smallMLP0.91366, largeMLP0.91636,
smallDMPNN0.91915, largeDMPNN0.92497. Logistic0.90465, ExtraTrees0.91500.
Seed47 largeDMPNN AUROC0.91578. Выбран largeDMPNN; одиночная модель всегда
seed11, а не лучший seed. Ансамбль — фиксированное среднее 11/29/47.

## Одна отложенная оценка

Протокол `configs/research/b3db_assessment_v1.json` закреплён до оценки.
Primary: AUROC seed11 single минус ExtraTrees, 1 000 парных bootstrap samples
по химическим семействам, 95%CI. Единственное primary сравнение.
Предсказания всех замороженных моделей записаны до открытия holdout labels;
контроли воспроизведены с проверкой validation prediction parity.

- Single 1 175 491 parameters: AUROC **0.82993**, AP0.79670, Brier0.19145.
- ExtraTrees: AUROC **0.81382**, AP0.78964, Brier**0.18243**.
- Logistic: AUROC0.78695, AP0.77916, Brier0.20970.
- Fixed three-seed ensemble 3 526 473 parameters: AUROC**0.84022**,
  AP0.81548, Brier0.19185. Это secondary, не новый выбранный primary.

Primary AUROC delta +0.01612; 95%CI **[-0.01152, +0.04621]**.
Статус **NO_CONFIRMED_PRIMARY_GAIN**. Положительная точечная разница не
подтверждает превосходство; Brier у ExtraTrees лучше. Это не сравнение
с Malinois: иной endpoint, иной dataset и другая задача.
Auxiliary logBB MAE single0.47108 / ensemble0.44325 на91молекуле;
binary controls используют TRAIN mean, поэтому сильный regression win не заявляем.
Этот holdout теперь consumed; никакого tuning с новым independent claim на нём.

## Inference и измеренные ресурсы

Пакет: `artifacts/b3db_models_v1/export_agent_run/bundle`.
Только веса, normalization и manifest; inference требует установленного pinned
Minimol runtime, PyTorch/RDKit/NumPy/scikit-learn. Runtime не vendored.
Пакет переносим между каталогами, но не является dependency-free executable.
Размер4 710 380байт без dependencies. На всех959validation inputs CPU/GPU
max absolute error4.77e-7. Копия пакета проверена из `/tmp` с запретом чтения
workspace `data/` и `artifacts/` во время prediction.
Invalid и >256atoms возвращают null с причиной, строки не исчезают.

На текущем CPU, два thread, stateless API с загрузкой/featurization:
batch1 p50≈7.8ms, batch32≈59ms, batch256≈528ms. Всего три повтора: p95
описательный, не production latency guarantee. Peak process RSS≈733MiB
включает Python/runtime; размер весов не равен полной стоимости serving.

```python
from minimol.b3db_inference import predict
predict("artifacts/b3db_models_v1/export_agent_run/bundle", [{"smiles": "CCO"}])
```

Typed tools: b3db.data.prepare, b3db.screen, b3db.confirm, b3db.assess,
b3db.bundle.export/verify, b3db.predict. Экран допускает runner wall_seconds
до1800; остальные операции сохраняют лимит300. GPU0 явный, GPU1 не используется.

Основные evidence: `artifacts/b3db_models_v1/{data,screen,confirmation,assessment}/report.json`,
`isolated_parity_and_profile.json`, actual export/verify/predict agent receipts.
Все raw data, веса, predictions и artifacts игнорируются Git; публикации нет.

## Следующие улучшения

Calibration/Brier и перенос на новую химию требуют отдельного development
протокола и новой замороженной оценки. Не исправлять их по этому holdout.
External175 остаётся reserved, но overlaps и общие references требуют отдельной
eligibility-проверки; его нельзя объявить независимой лабораторией.
Вначале закончить аналогичный bounded цикл для Solv на явно разрешённом AqSolDB,
затем narrow GB1 release checks. Для logBB нужны Ridge/trees на измеренном logBB,
источники/единицы и отдельный primary; нынешняя auxiliary голова этого не заменяет.
