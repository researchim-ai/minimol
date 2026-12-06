# GB1: улучшение рецепта без увеличения модели

Новый default research candidate — **19 073 параметра**,та же one-hot MLP
architecture,собственные веса с нуля. На consumed blocked-context test
Spearman **0.67483** против сильного HGB rank reference **0.59603**.
Фиксированный ансамбль57 219parameters: **0.67727**.
Это улучшение в одном конкретном GB1 assay,не heldout-protein/SOTA claim.

## Контракт и право использования

Сохранён assay `SPG1_STRSG_Wu_2016`,149 360processed measured mutants,
WT исключён,никакого imputed supplement2 или чужих весов. Source-specific
review:[ProteinGym GB1](../LICENSES/ProteinGym_GB1_Release_Review_v1.md).
Publisher CC BY4.0 и official distribution declaration отделены от отсутствующего
HF license field. LOCAL_USE не является лицензией. Обязательны source attribution
и описание preprocessing;публикация и лицензия собственных весов не выбраны здесь.

TRAIN120 249/VAL13 399/TEST15 712,те же blocked middle-two-site contexts.
TRAIN/VAL используются для нового обучения/отбора;старый test уже consumed.
Score units остаются `ProteinGym_DMS_score`,не Kd/вероятность.

## Восемь заранее закреплённых fits

`configs/research/gb1_rank_protocol_v1.json`:4recipes×seed11/29.
Модели: прежняя19kMLP и30 529parameter factorized epistasis network:
position-AA embeddings16,попарные elementwise products шести пар,MLP readout.
У factorized варианта нет отдельной случайной lookup-строки для невиданного
middle-pair context — взаимодействия собираются из общих AA representations.

Target `z=log1p(y/0.01)`;предсказание z через softplus,обратное преобразование
`y=0.01*expm1(z)` в исходные units,без переписывания measured labels.
MSE либо Huber на TRAIN-standardized z;ranking recipe добавляет0.2paired
logistic loss,пары строятся циклическим сдвигом случайного minibatch,
разности z<0.1 считаются ties. Это фиксированная heuristic,не оценённый уровень
экспериментальной погрешности. Complexity O(batch),не pair matrix O(batch²).

AdamW lr0.001,weight_decay0.001,clip5,batch4096,dropout0.1,
100epoch/90second caps,early stop после20epochs с patience15,
eligibility≥5полных эпох. GPU0,deterministic algorithms,без GPU1.

Средний VAL Spearman:

- MLP+log+MSE:0.72138.
- **MLP+log+Huber+rank:0.74282**,выбран по VAL,не по test.
- Factorized+log+MSE:0.70374.
- Factorized+log+Huber+rank:0.72799.

HGB-absolute VAL reference0.64725. Восемь fits заняли37.60секунд суммарного
fit-time. Третий фиксированный seed47:VAL0.74282,4.89секунды,100epochs.
Single всегда seed11;ensemble — равное среднее11/29/47.
Отбор после test не менялся. Более сложная архитектура не победила:результат
поддерживает пользу нового **совместного рецепта**,но не изолирует причинный
эффект loss отдельно от target link,decoder или batch/optimizer dynamics.

## Одна новая оценка на прежнем test

Все weights и export manifests закреплены до оценки. Frozen control predictions
повторно использованы из предыдущей проверки,проверены hash/record alignment.
Новые predictions записаны до открытия labels этой стадией. Это повторная
оценка consumed archive,не новая независимая validation.

- **Новый single:**MAE0.021782 /RMSE0.127512 /Spearman0.674832.
- **Новый ensemble:**0.019968 /0.116011 /0.677269,secondary configuration.
- HGB-absolute rank reference:0.040775 /0.224579 /0.596030.
- HGB-squared MAE reference:0.036417 /0.187653 /0.461993.
- Прежний single:0.042269 /0.178770 /0.469051.
- Прежний ensemble:0.066285 /0.224043 /0.517282.

Primary single-minus-HGB rank delta **+0.07880**,1 000paired bootstrap samples
по42контекстам,95%CI **[+0.06219,+0.09467]**. Статус **ARCHIVED_RANK_GAIN**.
Secondary MAE difference относительно того же HGB-absolute **-0.01899**,
CI[-0.03196,-0.00906]. Новый single точечно лучше также HGB-squared по всем
трём метрикам,но отдельная primary significance против него не заявлена.
Не заявляется превосходство над всеми published GB1 models или official CV.

## Inference

`artifacts/gb1_rank_v1/{single,ensemble}`:inference-only tensors и JSON manifest,
нет TRAIN/reference feature caches/optimizer. Вход — assay_id и четыре AA на
paper sites39/40/41/54 либо полный совпадающий reference с изменениями только
на ProteinGym full-reference sites265/266/267/280(1-based).
До4096records,unsupported input отклоняется явно. WT `VDGV` не был в TRAIN.
Seed disagreement не является калиброванной biological uncertainty.

На всех13 399VAL rows CPU/GPU maxabs single5.61e-6,ensemble2.71e-6.
Relocated/tmp prediction с блокировкой workspace data/artifacts PASS.
Payload single82 408bytes,ensemble243 524bytes,без runtime dependencies.
CPU stateless batch1 p50≈1.35ms single/2.86ms ensemble,3повтораописательные.
Нужен установленный закреплённый Minimol code и dependencies;не standalone binary.

```python
from minimol.gb1_rank_inference import predict
predict("artifacts/gb1_rank_v1/single", [
    {"assay_id": "SPG1_STRSG_Wu_2016", "amino_acids": "VDGV"}
])
```

Evidence: `artifacts/gb1_rank_v1/{screen,confirmation,assessment}/report.json`,
`isolated_parity_and_profile.json`;старые GB1 reports/weights сохранены.
Для independent claim нужен новый frozen cohort/protocol,не повтор15 712test
variants. Следующий релизный шаг — source notices/weight-license decision и
новая независимая проверка там,где её можно корректно организовать.
