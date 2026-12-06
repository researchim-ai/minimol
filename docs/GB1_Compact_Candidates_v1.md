# Minimol-GB1: переносимый четырёхпозиционный эксперт и усиленное сравнение

Пакеты существующих собственных моделей готовы: single seed11 **19 073**
параметра, фиксированный ансамбль11/29/47 — **57 219**. Новых neural fits нет.
Сильные контроли показали, что это исследовательский кандидат, а не победитель
по ранжированию. Исторический выигрыш над простыми Ridge не удалён, но не
подменяет сравнение с более сильными моделями.

## Единственный поддерживаемый assay

`SPG1_STRSG_Wu_2016`, обработанный ProteinGym, ровно149 360измеренных mutant
строк,WT исключён. Позиции GB1 в статье39/40/41/54,WT `VDGV`.
В полном reference ProteinGym это265/266/267/280,нумерация с1;в metadata с0:
264/265/266/279. Другие позиции полного reference изменять нельзя.
Input — четыре canonical amino acids или полный reference-length sequence,
обязательно с assay_id. Это не модель произвольных белков, не Kd/вероятность,
не clinical-effect predictor. WT prediction не является измеренной WT fitness.

Значения остаются в исходных `ProteinGym_DMS_score` units. Веса обучены с нуля
на TRAIN,standardization только TRAIN. Label/source QC не означает blind lab test.
Imputed supplement2 не использован; clinical shards и чужие веса не получены.

## Права и provenance

Новый [source-specific review](../LICENSES/ProteinGym_GB1_Release_Review_v1.md)
закрепляет официальный publisher XML с явной CC BY4.0,author supplement1 DOI,
MIT declaration официальной ProteinGym distribution и точную HF API revision.
HF cardData **не имеет license field**;мы не приписываем ей MIT. LOCAL_USE
является внутренним статусом,не лицензией. Обязательны Wu2016/ProteinGym
attribution,точная revision,описание extraction/split/scaling и отсутствие
endorsement. Это не blanket clearance ProteinGym и не автоматический выбор
лицензии наших весов. Публикация не выполнена.

Все evidence files сохранены отдельно от Git в `artifacts/gb1_release_v1/`.
Первичная статья:[Wu et al.,eLife2016](https://doi.org/10.7554/eLife.16965).
Таблица source имеет ранее подтверждённые checksum/reconstruction/row-count
checks;каждая processed label заново с оригинальным supplement не сравнивалась.

## Усиленная оценка без изменения neural weights

Старый blocked-context split сохранён: TRAIN120 249строк/322контекста,
VAL13 399/36,test15 712/42. Group — пара аминокислот на средних двух сайтах;
все variants одной пары находятся в одной части. Это не official ProteinGym
CV и не heldout-protein generalization. Test уже оценивался ранее.

Добавлены три заранее фиксированных CPU fit:

- Categorical HGB squared-error и absolute-error:4позиции,160boosting iterations,
  leaf31,minleaf64,lr0.1,L2=1,maxbins32,seed11,early_stopping=False.
- Pairwise Ridge alpha10 в log1p-TRAIN target space с expm1 inverse и
  заранее объявленным nonnegative output. Исходные labels не переписаны.

Сохранены additive/pairwise raw Ridge на тех же TRAIN и TRAIN mean/median.
Все fits используют только TRAIN,контроль выбирается по VAL,не по test.
VAL ranking reference — HGB-absolute(rho0.64725),MAE reference — HGB-squared
(MAE0.04153). Зафиксированный single — seed11,не выбранный по новой оценке seed.

## Результат на consumed test

- Single19k: **MAE0.04227 /RMSE0.17877 /Spearman0.46905**.
- Fixed ensemble57k: **0.06628 /0.22404 /0.51728**.
- HGB-absolute: **0.04078 /0.22458 /0.59603**.
- HGB-squared: **0.03642 /0.18765 /0.46199**.
- Pairwise-log1p:0.06083 /0.23408 /0.39049.
- Старый additive raw:0.14325 /0.30473 /0.47656.
- Старый pairwise raw:0.11292 /0.24740 /0.32793.
- TRAIN median:MAE0.06102,Spearman null;константа не ранжирует варианты.

Primary сравнение:single Spearman минус VAL-selected rank control,
1 000paired bootstrap samples по42контекстам. Delta **-0.12698**,
95%CI **[-0.16671,-0.09058]**: single хуже HGB-absolute по ранжированию.
Статус **NO_CONFIRMED_ARCHIVED_RANK_GAIN** не означает равенства: здесь CI
подтверждает отрицательную разницу. MAE single минус HGB-absolute+0.00149,
CI[-0.00368,+0.00523];выигрыш MAE не подтверждён. Сильнейший MAE-контроль
HGB-squared также лучше single точечно. Single RMSE ниже обоих HGB,но это
secondary metric,не основание назвать модель общим победителем.
Ансамбль не гарантированно улучшает каждую метрику:его MAE хуже single и median.

Все predictions сохранены до открытия labels этой стадией. Test consumed,
нового независимого подтверждения нет;подбирать следующую модель по нему нельзя.

## Пакеты и проверка inference

`artifacts/gb1_release_v1/single` и `ensemble`: только tensor weights,
TRAIN normalization и manifest. Нет TRAIN rows,labels,reference feature caches
или unsafe external pickle. Current locally trained controls используют pinned
joblib только для исследовательского сравнения;они в preview не включены.

На всех13 399VAL rows совпадение с сохранёнными исходными GPU predictions:
single maxabs5.73e-7,ensemble2.23e-7. Копии пакетов проверены из `/tmp`
с запретом чтения workspace data/artifacts во время prediction.
Проверены full-sequence/four-letter equivalence,assay mismatch,unknown amino
acids,изменения вне четырёх сайтов,hash tampering,фиксированное среднее seed.

Payload single81 683байта,ensemble241 071байт **без runtime dependencies**.
На текущем CPU,2thread,stateless API с загрузкой/featurization:
single p50 batch1≈1.25ms/32≈1.36ms/256≈1.93ms;
ensemble≈2.83/2.83/3.25ms. Три повтора:описательный profile,не production p95.
Peak process RSS≈595MiB включает Python/runtime. Требуются установленный
Minimol с закреплённым кодом,PyTorch,NumPy,pandas,SciPy,scikit-learn/joblib;
это не standalone binary и не обещание такого RAM для другой реализации.

```python
from minimol.gb1_inference import predict
predict("artifacts/gb1_release_v1/single", [
    {"assay_id": "SPG1_STRSG_Wu_2016", "amino_acids": "VDGV"}
])
```

До4096records за вызов. Unsupported input отклоняется явно,без silent repair.
Seed disagreement ансамбля — не калиброванная биологическая неопределённость.

## Следующая разработка

GB1 не входит в headline как rank winner. Новый development protocol может
проверить loss/target link,global epistasis,interaction-aware features и ranking
objective относительно HGB. Отбирать только на development;для independent
claim нужна новая frozen assessment,не повтор15 712просмотренных variants.
Пока сохраняем компактный narrow expert и честное сравнение как часть research
studio. Solv остаётся наиболее сильным текущим кандидатом по measured quality.
