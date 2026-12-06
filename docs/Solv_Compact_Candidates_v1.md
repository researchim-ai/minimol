# Minimol-Solv: компактный кандидат с выигрышем на архивном AqSolDB

Получена собственная модель **381 634 параметра**, обученная с нуля. На полном
архивном test её MAE **0.76433**, у сильнейшего matched control **0.87120**:
ошибка ниже на **12.27%**. Фиксированный ансамбль трёх seed: **0.73591**,
размер ансамбля **1 144 902 параметра**. Это локальный research candidate,
не независимый новый benchmark, не общий ADMET/SOTA и не сравнение с Malinois.

## Источник, единицы и права

Источник — закреплённый TDC Solubility_AqSolDB archive, author AqSolDB CC0,
TDC publisher CC BY4.0, согласно сохранённому endpoint review и metadata binding.
См. `LICENSES/TDC_ADMET_Endpoint_Review_v1.md` и `configs/rights/tdc_admet_v1.json`.
Новые fits прошли `ALLOWED_BY_REVIEWED_DECLARED_TERMS`. Сохранены обязательства:
цитировать авторов/TDC, ссылку на лицензию, описать preprocessing, не подразумевать
endorsement. Это не blanket permission всех данных/весов проекта; публикации нет.

Target — **log10(S), S в mol/L**, как определено в
[первичной статье AqSolDB](https://doi.org/10.1038/s41597-019-0151-1).
Состав разнороден по исходным исследованиям; нет обещания фиксированных pH,
температуры, intrinsic solubility либо точности нового лабораторного измерения.
Biogen logµg/mL при pH6.8 и другие endpoints не добавлялись как те же labels.
Использован architecture code B3DB, **не его обученные веса**.

## Исправление development split

Старый canonical/scaffold contract содержал4 897TRAIN/3 088VAL/1 997TEST.
В нём нет canonical overlap, но обнаружены17общих connectivity identities без
stereo между TRAIN и VAL —21строкаTRAIN. В новом versioned contract эти строки
исключены из TRAIN по структурам до fits. Теперь **4 876TRAIN /3 088VAL**,
нулевое пересечение canonical, connectivity и scaffold groups между ними.
Аудит SMILES test также дал0connectivity overlaps с обеими development частями.
Reference labels test при подготовке/screen/confirmation не читались.
Старые splits/weights/reports не изменены.

Все новые neural/linear/tree models обучены на одинаковых4 876строках.
Прежние66kрезультаты имеют другой training scope и не являются controlled
architecture ablation. Новая оценка сохраняет все1 997строк и исходный порядок.
В test две невалидные структуры1159/1160 и одна слишком большая171;
для всех новых моделей/контролей применён одинаковый заранее объявленный
TRAIN-median fallback с флагом. Строка171 имеет388атомов, больше лимита256.
Ни одна строка не выброшена из MAE. Максимум TRAIN atoms185, VAL100.

## Воспроизводимый отбор

Протокол: `configs/research/solv_screen_v1.json`, code/data SHA256 pins.
Два семейства: log1p Morgan2048 radius2/chiral counts +8дескрипторов MLP
и directed bond/stereo MPNN +descriptor readout; scalar regression head.
MLP271 617/979 137параметров; MPNN381 634/1 175 042.
Дескрипторы/target стандартизованы только на TRAIN; descriptors clip±10.
Loss L1 standardized target, AdamW lr0.001/weight_decay0.0001, dropout0.1,
batch64, gradclip5. Максимум160эпох/90секунд на screening fit;
early stop по VAL MAE после минимум15эпох, patience15. Eligibility≥5полных эпох.
Равный wall-time limit не гарантирует равную сходимость.

Восемь fits, seed11/29, суммарно95.45секунд fit-time, GPU0.
Mean VAL MAE: smallMLP0.87957, largeMLP0.86144, smallMPNN**0.66204**,
largeMPNN0.67306. Выбран smallMPNN, не более крупная сеть.
Третий заранее заданный seed47: VAL MAE0.66211,25.53секунд,45эпох.
Выбор после него не менялся. Single всегда seed11; ансамбль — среднее11/29/47.

Четыре matched controls: Ridge(alpha10,lsqr) и ExtraTrees(128trees,leaf2,
max_features0.5,seed11) на bit/count Morgan с теми же дескрипторами.
Лучший контроль выбран **до test**, по минимальной VAL MAE: ExtraTrees-count
0.78186. Экспортированы numeric tree arrays/linear coefficients, проверена
parity со sklearn; unsafe external pickle не использован.

## Полная архивная оценка

`configs/research/solv_assessment_v1.json` закреплён после freeze weights и до
новой оценки. Предсказания сохранены до декодирования test labels этой стадией.
Primary — single seed11 MAE минус VAL-selected control. 2 000 парных bootstrap
по scaffold/connectivity families, фиксированный bootstrap seed20261204.

- Single: **MAE0.76433 /RMSE1.07836 /Spearman0.86860**.
- ExtraTrees-count: **0.87120 /1.18609 /0.83555**.
- ExtraTrees-bit:0.88755 /1.20350 /0.82829.
- Ridge-count:1.10658 /1.54270 /0.76347.
- Ridge-bit:1.18642 /1.59946 /0.73654.
- Fixed ensemble: **0.73591 /1.05625 /0.87581**, secondary configuration.
- Other fixed seeds: seed29MAE0.75968, seed47MAE0.75179.

Primary MAE difference **-0.10687**,95%CI **[-0.15138,-0.06684]**.
Статус **ARCHIVED_COHORT_PRIMARY_GAIN**: CI целиком в пользу single на данном
архивном наборе. Все три seed имеют MAE ниже primary control; лучший seed
по test не выбирался. Для ensemble отдельная primary significance не заявляется.
Undefined Spearman константного TRAIN median представлен null.

Test уже использовался прежними экспериментами проекта. Поэтому это
улучшение на consumed archive, не независимое подтверждение нового study,
не official training protocol/leaderboard submission. Не тюнить следующий
независимый релиз по этим1 997labels; для такого claim нужен новый frozen cohort.

## Готовый локальный inference

Single: `artifacts/solv_models_v1/export_single_agent_run/bundle`.
Ensemble: `artifacts/solv_models_v1/export_ensemble_agent_run/bundle`.
Payload — weights, normalization, manifest; TRAIN features/labels не нужны.
Runtime требует установленного pinned Minimol/PyTorch/RDKit/NumPy/pandas/
scikit-learn/SciPy и не включён в размер payload. Пакеты переносимы по каталогам,
но это не standalone binary и не обещание работы без dependencies.

На всех3 088VAL rows CPU/GPU maxabs single1.23e-6, ensemble5.12e-7.
Оба пакета проверены из `/tmp` с запретом чтения workspace data/artifacts
во время prediction. Invalid/>256atoms возвращают fixed TRAIN median с причиной;
входы и выходы1:1, поддерживается1..4096SMILES за вызов.

Измеренный single payload1 534 940байт; ensemble4 599 123байта. На текущем CPU,
два thread, stateless API с загрузкой/featurization: single p50 batch1≈4.3ms,
batch32≈27.6ms,batch256≈169ms; ensemble≈10/40.7/253ms.
Три повтора: p95 описательный, не production guarantee. Peak process RSS
около708MiB включает runtime; параметров/bytes недостаточно для оценки RAM.

```python
from minimol.solv_inference import predict
predict("artifacts/solv_models_v1/export_single_agent_run/bundle", [{"smiles": "CCO"}])
```

Typed tools: solv.data.prepare/screen/confirm/assess/bundle.export/verify/predict.
Screen runner до1800секунд, остальным300; GPU0 задаётся явно, GPU1 не используется.
Веса/reports/raw/predictions остаются ignored Git artifacts. Автопубликации нет.

Evidence: `artifacts/solv_models_v1/{data,screen,confirmation}/report.json`,
`assessment_agent_run/assessment/report.json`, `isolated_parity_and_profile.json`,
actual export/verify/predict agent receipts.

## Дальше

Завершить source-specific model-release review/model cards и narrow GB1 matched
reference/package checks. Для Solv независимого claim — новый сопоставимый
measured logS cohort с reviewed provenance, химическим overlap audit и frozen
protocol; не смешивать endpoints и не выдавать повтор этого test за новый.
Новый локальный кандидат уже полезен как компактный AqSolDB research regressor;
победа над каждой существующей работой для этого не требуется.
