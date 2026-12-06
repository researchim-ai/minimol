# Растворимость: общий MAE backend, полный архивный test и переносимые модели

4 декабря 2026 завершён пилот AqSolDB: три компактные сети, четыре контроля,
оценка полного исходного test и четыре inference-пакета. Нейросеть лучше Ridge,
но уступает ExtraTrees; улучшения относительно всех контролей нет.

## Данные и ограничения

Использован прежний локальный архив TDC `solubility_aqsoldb` после canonical
подготовки: **4897 TRAIN,3088 validation,1997 test**. Исходная задача и источник
описаны на [странице TDC](https://tdcommons.ai/single_pred_tasks/adme/#solubility-aqsoldb),
ссылающейся на Sorkun, Khetan, Er, *AqSolDB*, Scientific Data6,143(2019).
Дополнительные данные/внешние веса не загружались.

Все1997test-строк и исходный порядок сохранены. Две структуры в позициях1159,
1160(с нуля) не разбираются текущим RDKit. До обучения для всех neural/control
прогнозов зафиксирован fallback: TRAIN median **−2.3750473352**, с явным флагом.
Неизвестные test Y не использовались для определения fallback; строки не удалены.
Точные canonical identities и непустые scaffolds development/test не пересекаются.
Near-duplicate equivalence и межлабораторная независимость не доказаны.

Внутренний scaffold-group split собственный,seed11; не официальный TDC multi-run
training protocol. Архив публичный и мог оцениваться исторически. Этот test не
называется новой независимой когортой. Подготовка и её ограничения:
`docs/ADMET_Canonical_Recovery_v1.md`. Старые данные, веса и scores сохранены.

## Общий backend для continuous ADMET

Новый `research_admet_continuous.py` работает с закреплённым continuous endpoint,
чья основная метрика MAE. Endpoint берётся из отдельного протокола и source-report;
binary задачи и Spearman-primary задачи этим контрактом не покрываются.
Наличие backend не означает автоматическое научное подтверждение других endpoints.

Нормализация descriptors и target задаётся только TRAIN. Цель прямая:
`(Y−TRAIN mean)/TRAIN scale`; при inference выполняется обратное преобразование.
В отличие от Lipo, **cLogP не прибавляется к прогнозу растворимости**.
Он остаётся одним из восьми структурных descriptors наряду с Morgan2048.
Общие feature/architecture/tree primitives импортируются из frozen
`research_lipo.py`, чей hash тоже закреплён. Старый код не изменён.

Протокол: `configs/research/solubility_protocol_v1.json`, зафиксирован до fits.
Сеть2056→32→16→1,SiLU/dropout0.1,**66369параметров**,seed11/29/47.
L1 direct-target loss;AdamW lr0.001/weight_decay0.01,batch512;
до160epochs,patience25после30epochs,до120секунд на fit,GPU0/8%памяти.
Checkpoint по validation MAE,earliest tie. Лучшие epochs16/25/26;
завершены41/50/51epochs. Фиксированный mean трёх predictions:**199107параметров**.
Ни seed, ни состав ансамбля не выбирались по test.

Контроли до test:Ridge alpha10;ExtraTrees128/min_leaf2/max_features0.5/seed11;
среднее пяти ближайших TRAIN-строк по Tanimoto;TRAIN median.
Ridge/ExtraTrees используют squared-error fitting,нейросеть L1;общая основная
оценка MAE. Контроли не являются исчерпывающим сравнением со всеми публикациями.

## Исправление metadata без повторного обучения

Первый control fit завершил сохранение численных весов и validation predictions,
но запись JSON отчёта упала:Spearman для постоянной медианы получился NaN.
Прежний код проверял `std>0`;roundoff не гарантирует точный ноль для константы.
Исходный FAILED receipt сохранён в `artifacts/solubility_pilot_v1/controls_agent_run`.

Отдельный frozen `research_admet_continuous_checks.py` проверяет range константы
и записывает неопределённую корреляцию как null. Он восстановил отчёт из
сохранённых файлов **без refit и изменения численных весов**. Повторный расчёт
совпал с сохранёнными pre-failure predictions побитно. Исправление не затронуло
MAE/RMSE,выбор checkpoint или прежние BBB/Lipo результаты.

Канонический control route:
`artifacts/solubility_pilot_v1/controls_recovered_agent_run_v2/controls`.
Агентская операция `admet.continuous.controls` теперь вызывает проверяющий wrapper,
который сохраняет original fit и формирует корректный отчёт. Прямой исторический
CLI исходного численного модуля сохранён для provenance;предпочитать wrapper.
`admet.continuous.recover-controls` восстанавливает уже сохранённые numeric fits.

## Качество на полном test

Validation MAE single11/29/47:1.039315/1.039726/1.036873;
ExtraTrees0.851051;Ridge1.184170. Рецепт и члены ансамбля после этого не менялись.

Полный test1997,включая оба fallback:

- Fixed ensemble:**MAE1.078431**,RMSE1.411770,Spearman0.772770.
- Single11:MAE1.089787;single29:1.079942;single47:1.094534.
- ExtraTrees:**MAE0.896633**,RMSE1.216247,Spearman0.823763.
- Ridge:MAE1.198908;Tanimoto5:1.315570;TRAIN median:1.942010.

Paired2000 bootstrap по nonempty Murcko scaffolds/acyclic identities;неразбираемые
строки остаются отдельными cluster IDs. Разница MAE ensemble-minus-ExtraTrees:
+0.181798,95%CI[+0.109474,+0.248474]. Нейросеть уступает деревьям.
Против Ridge:−0.120476,CI[−0.176129,−0.076852];против Tanimoto5 и медианы
интервалы также ниже нуля. Интервалы exploratory,без family-wise поправки.

Predictions всех моделей и исходные row IDs сохранены до декодирования test Y.
Отдельный тест подтверждает этот порядок и наличие invalid-строки с TRAIN fallback
до открытия её Y. Native-пакеты воспроизводят все1997предсказаний до scoring.
Отчёт:`artifacts/solubility_pilot_v1/assessment_agent_run/assessment/report.json`.
Текущий test теперь оценён;повторная настройка по нему не будет независимой проверкой.

## Inference и проверка переноса

Четыре пакета в `artifacts/solubility_pilot_v1/bundle_{single,ensemble,ridge,extra_trees}_agent_run/bundle`:

- Single11:269713байт,66369параметров.
- Fixed ensemble:806446байт,199107параметров;три сети,не одна модель на66k.
- Ridge:10414байт,2057коэффициентов.
- ExtraTrees:14971764байта;размер деревьев не называется neural parameter count.

Это веса/коэффициенты/численные массивы деревьев,нормализация и descriptor.
TRAIN-молекулы,сырые метки и Tanimoto reference memory не включены;pickle нет.
Размеры исключают runtime dependencies. Требуется установленный Minimol+chem extra.

```python
from minimol.admet_continuous_inference import predict

result = predict("/absolute/path/to/copied/bundle", [{"smiles": "CCO"}])
```

Выход:value/endpoint/valid_structure/fallback. Поля кроме SMILES,включая Y,
отклоняются. Реальные invalid-структуры сохраняют fixed_train_median fallback.
Все четыре пакета перенесены в temporary directory:256validation структур и
две реальные invalid-структуры test воспроизведены точно с Python open-guard
на исходные data/artifacts. Это проверка зависимости serving,не security sandbox.
CPU/GPU0 max drift6.15e-7<1e-5. Native/Hub/agent маршруты каждого пакета проверены.

Операции агента:`admet.continuous.train/controls/recover-controls/bundle.export/`
`bundle.verify/assess` плюс общий `model.predict`. Протоколы остаются endpoint-specific.

## Права и дальше

TDC указывает CC BY4.0 для AqSolDB;в этой работе сохранена существующая LOCAL_USE
политика локального архива и source-specific attribution,без автоматического
повышения прав на публикацию всей серии. Данные и веса в игнорируемом artifacts,
публичных загрузок/commit/push нет. Внешние source files не добавлены в Git.

На восстановленном протоколе оценены BBB,Lipo,Solubility — **3из22** endpoint,
остальные19не закрыты этой работой. Далее endpoint-specific bounded протоколы;
PPBR/clearance-hepatocyte требуют review повторных измерений. Для новых независимых
утверждений по уже оценённым endpoints нужна новая заранее закреплённая когорта.
