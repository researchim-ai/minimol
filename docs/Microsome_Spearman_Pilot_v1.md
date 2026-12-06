# Microsomal clearance: Spearman-контракт и компактные ranking-модели

4 декабря2026 завершён первый Spearman-primary ADMET-пилот: TRAIN ranking,
три обучения,контроли,полный архивный test и переносимые пакеты. Ансамбль имеет
более высокую точечную корреляцию,чем контроли,но убедительного выигрыша нет.

## Источник и границы

Локальный TDC `clearance_microsome_az`:715TRAIN,166validation,221test.
Метрика Spearman сверена с
[официальным ADMET Group overview](https://tdcommons.ai/benchmark/admet_group/overview/).
Дополнительные источники/веса не скачивались. В этом endpoint нет quarantine,
неразбираемых test-структур и test identity-повторов. Все221исходные test-строки
и их порядок сохранены. Development/test canonical identity и непустые scaffolds
не пересекаются;near-duplicate и межлабораторная независимость не проверены.

Inner scaffold-group split собственный,seed11;это не официальный TDC multi-run
training protocol. Архив мог использоваться в исторической работе,поэтому test
не называется новой независимой когортой. Подготовка и её ограничения:
`docs/ADMET_Canonical_Recovery_v1.md`. Старые данные/веса/оценки не изменены.

## Новый ранговый контракт

`research_admet_rank.py` принимает только source с primary Spearman.
Цели обучения — midrank percentiles,вычисленные **только по TRAIN Y**:
`(average_rank(Y)−0.5)/N`. Для ties используется одинаковый average rank;
попарная loss исключает равные target ranks. Это преобразование существующих
измерений,а не генерация новых экспериментальных labels.

Вход:Morgan2048radius2/chirality+восемь RDKit descriptors.
TRAIN задаёт нормализацию descriptors и fallback. Общие frozen primitives
`research_lipo.py` импортируются с отдельным code hash;старые численные модули
не изменялись. Сеть2056→32→16→1,SiLU/dropout0.1,**66369параметров**,sigmoid score.

Выход API — `rank_score`,endpoint,valid_structure,fallback. Score предназначен
для упорядочивания исходного endpoint Y. Он не выражен в физических единицах,
не является вероятностью события или автоматически предпочтительностью препарата.
Ridge может давать score вне[0,1];это допустимо для ordering,не probability.
Абсолютные MAE/RMSE клиренса по этим scores не вычисляются.

Протокол:`configs/research/microsome_rank_protocol_v1.json`,зафиксирован до fits.
Loss:MSE score к TRAIN midrank +0.1 pairwise logistic loss на logits.
AdamW lr0.001/weight_decay0.01,batch128,до160epochs,
patience25после30epochs,до120секунд на fit,GPU0/8%памяти.
Checkpoint по **максимальному validation Spearman**,earliest tie.
Seeds11/29/47,лучшие epochs23/27/24,завершены48/52/49epochs.
Все fits завершены. Фиксированный mean трёх scores:**199107параметров**.

Контроли зафиксированы до test:Ridgealpha10,ExtraTrees128/min_leaf2/
max_features0.5/seed11,Tanimoto5TRAIN-row mean,constant TRAIN-rank median.
Они обучены на тех же TRAIN midranks и признаках. У постоянного score Spearman
**null**,не ноль. Он не включён в paired correlation comparisons как числовой
контроль. При bootstrap undefined correlation также не заменяется нулём;
валидные реплики считаются отдельно.

Fallback для invalid SMILES:TRAIN-rank median **0.4972027838230133**,одинаковый
для всех вариантов и зафиксированный до test. В текущем test fallback не понадобился.

## Результат

Validation Spearman single11/29/47:0.566040/0.580472/0.575105.
Ridge0.579812;ExtraTrees0.520091;Tanimoto0.519101. После этого seed и состав
ансамбля не менялись. Single-пакет использует заранее выбранный seed11.

На всех221архивных test-строках:

- Fixed ensemble:**Spearman0.524279**.
- Single11:0.521168;single29:0.518918;single47:0.524360.
- Ridge:**0.506840**.
- ExtraTrees:**0.492103**.
- Tanimoto5:**0.515937**.
- Constant:null.

Paired2000 bootstrap по124nonempty Murcko scaffold/acyclic canonical clusters.
Разница ensemble-minus-Ridge:+0.017438,95%CI[−0.041201,+0.058006];
против ExtraTrees:+0.032176,CI[−0.070780,+0.125401];
против Tanimoto5:+0.008341,CI[−0.083336,+0.130485]. Все интервалы пересекают ноль.
Это точечный плюс,**не подтверждённое превосходство/SOTA**. Интервалы exploratory,
без family-wise поправки. Лучший test seed не выбирался для нового fit или package.

Predictions всех вариантов и source-row IDs записаны до декодирования test Y.
Отдельный тест проверяет порядок и fallback на invalid-примере с неизвестным Y.
Отчёт:`artifacts/microsome_rank_pilot_v1/assessment_agent_run/assessment/report.json`.
Предварительная фиксация:`artifacts/microsome_rank_pilot_v1/predeclaration.json`.

## Пакеты и агент

В `artifacts/microsome_rank_pilot_v1/bundle_{single,ensemble,ridge,extra_trees}_agent_run/bundle`:

- Single11:269657байт,66369параметров.
- Fixed ensemble:806398байт,199107параметров;три сети,не одна модель на66k.
- Ridge:10345байт,2057коэффициентов;линейный контроль,не neural architecture.
- ExtraTrees:2032446байт;деревья не считаются neural parameter count.

Внутри только веса/коэффициенты/численные массивы деревьев,нормализация и
descriptor. TRAIN-молекулы,сырые Y и Tanimoto reference memory не включены.
Pickle нет. Размеры исключают runtime dependencies;нужен Minimol+chem extra.

```python
from minimol.admet_rank_inference import predict

rows = predict("/absolute/path/to/copied/bundle", [{"smiles": "CCO"}])
# rows[0]["rank_score"] — ordering score, не physical clearance/probability.
```

Чужие поля,включая Y,отклоняются. Native пакеты воспроизводят все221score точно.
Перенос всех четырёх пакетов в temporary directory проверен на166validation
структурах+invalid-input,с Python open-guard на исходные data/artifacts;
разница0. Guard проверяет зависимости serving,не является security sandbox.
CPU/GPU0 max drift1.20e-7<1e-5. Native/Hub/agent маршруты каждого пакета проверены.

Новые операции:`admet.rank.train/controls/bundle.export/bundle.verify/assess`
и общий `model.predict`. Этот контракт покрывает Spearman-primary tasks;
binary AUROC/AUPRC и MAE остаются отдельными контрактами.

## Права и дальше

Сохранён source-specific LOCAL_USE локального архива из
`LICENSES/data_registry.csv`;нового разрешения на публикацию всей серии нет.
Все payloads в игнорируемом artifacts,новых данных/весов в Git нет.
Публичных загрузок,commit/push не выполнялось.

На восстановленном протоколе оценены BBB,Lipo,Solubility,Microsome —**4из22**.
Остальные18не закрыты историческими весами. Для утверждения о выигрыше текущего
ranking-пилота нужна новая заранее закреплённая независимая оценка большего объёма;
текущий test уже оценён. PPBR/clearance-hepatocyte и другие спорные повторные
измерения требуют отдельного review перед продолжением соответствующих endpoints.
