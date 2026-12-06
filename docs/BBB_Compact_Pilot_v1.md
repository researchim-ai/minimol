# BBB: компактные модели, архивный test и переносимый inference

4 декабря 2026 завершён ограниченный BBB-этап: подготовка → три обучения →
контроли → фиксированный ансамбль → полный архивный test → переносимые пакеты.
Нейросетевое улучшение не подтверждено: линейный контроль оказался лучше.

## Данные и протокол

Использован восстановленный архивный `bbb_martins` из
`artifacts/admet_canonical_v1/prepare_agent_run/data/bbb_martins`.
1 187 TRAIN, 421 validation, 406 исходных test-строк. Весь test и его порядок
сохранены, включая 12 повторных canonical identities. Консервативная подготовка
вывела 16 development-строк с различными Y для одной identity в quarantine;
это не доказательство ошибочности повторных измерений. Никакие test-метки
не использовались для такого решения.

Собственный scaffold-group inner split seed11 не называется официальным TDC
training protocol. Архив закреплён SHA256; согласованность его CSV проверена,
но это не новая upstream-аутентификация и не новая независимая когорта.
Исторический доступ проекта к этим публичным меткам не исключён.
Правила подготовки описаны в `docs/ADMET_Canonical_Recovery_v1.md`.

Основная метрика AUROC, как в
[описании BBB в TDC ADMET Group](https://tdcommons.ai/benchmark/admet_group/overview/).
Дополнительно считаются average precision, Brier, log loss и accuracy с заранее
фиксированным порогом 0.5. Вероятности не калибровались и не интерпретируются
как клинические вероятности проникновения препарата в мозг.

Фиксация до обучения: `configs/research/bbb_protocol_v1.json`.
Morgan2048 radius2 с chirality; MLP 2048→32→16→1, SiLU, dropout0.2,
66 113 параметров. AdamW lr0.001, weight_decay0.01, batch256, максимум160epochs,
patience25 после30epochs, максимум120секунд на fit. Чекпоинт выбирается только
по validation AUROC, при равенстве сохраняется первый. Три заранее заданных
seed11/29/47, ансамбль — среднее вероятностей всех трёх, 198 339 параметров.
Использована только GPU0, лимит8%памяти. Все три fit завершены без timeout.
Лучшие epochs18/19/15; завершены43/44/40epochs соответственно.

Контроли зафиксированы до test: LogisticRegression C1/lbfgs без поиска C,
пять ближайших TRAIN-молекул по Tanimoto с фиксированным разрешением ties,
и TRAIN prior. Контроли используют те же fingerprints и development split.
TRAIN повторные строки с одинаковыми Y сохранены: kNN использует TRAIN-строки,
а не гарантированно пять уникальных молекул.

## Результат

Validation AUROC seed11/29/47: 0.827990/0.825111/0.823339.
Logistic:0.846429;Tanimoto5:0.850748. Несмотря на отсутствие development-выигрыша,
заранее заданные seed и состав ансамбля не менялись.

Полный архивный test,406строк:

- Seed11 AUROC0.829933; seed29:0.816174; seed47:0.816135.
- Фиксированный ансамбль AUROC**0.820200**, Brier0.123614.
- Logistic AUROC**0.867261**, Brier0.107877.
- Tanimoto5 AUROC**0.854929**, Brier0.097635; его log loss0.909750 хуже logistic0.350144.
- TRAIN prior AUROC0.5.

Paired2000-replicate bootstrap по непустому Murcko scaffold, для ациклических
молекул — по canonical identity. Разница AUROC ensemble-minus-logistic:
−0.047061,95%CI[−0.097795,−0.001608]. Против Tanimoto5:
−0.034729,CI[−0.089262,+0.018816]. Нейросеть уступает logistic по основной метрике;
заявления о превосходстве нет. Интервалы exploratory, без family-wise поправки.

Все прогнозы и идентификаторы строк записаны в `predictions_before_labels.npz`
до декодирования test Y оценщиком. Отдельный тест проверяет этот порядок.
Ни выбор лучшего seed по test, ни повторный подбор порога/калибровки не выполнялись.
Предварительно выбранный single-пакет использует seed11; ансамбль сохраняет все seed.

Артефакты: `artifacts/bbb_pilot_v1/assessment_agent_run/assessment/report.json`,
`predeclaration.json`, `configs/research/bbb_assessment_v1.json`.

## Локальные inference-пакеты

Созданы три пакета, содержащие только веса/коэффициенты и descriptor:

- `artifacts/bbb_pilot_v1/bundle_single_agent_run/bundle`:seed11,66 113параметров,
  267 924байта вместе с descriptor.
- `artifacts/bbb_pilot_v1/bundle_ensemble_agent_run/bundle`:198 339параметров,
  802 319байт. Это три сети, а не одна модель на66k.
- `artifacts/bbb_pilot_v1/bundle_linear_agent_run/bundle`:2049logistic коэффициентов,
  17 607байт. Контрольная линейная модель, не новая нейросетевая архитектура.
  Обучающие молекулы и метки из общего control-файла в этот пакет не включены.

Пакеты можно перемещать за пределы workspace. Требуется установленный Minimol
с torch, numpy, scipy и RDKit; размер пакета не включает runtime dependencies.
Они не содержат исходный код runtime: версии численных модулей закреплены hash.

```python
from minimol.bbb_inference import predict

rows = predict("/absolute/path/to/copied/bundle", [{"smiles": "CCO"}])
```

Для logistic используется `minimol.bbb_linear_inference.predict` с тем же API.
Невалидная структура получает фиксированный TRAIN prior и явный
`valid_structure=False`, `fallback="fixed_train_prior"`; она не отбрасывается.
Чужие поля, включая метки, отклоняются. Пакеты локального исследования не
предназначены для медицинских решений.

После переноса в temporary directory, с Python open-guard на исходные `data/`
и `artifacts/`, native прогнозы совпали точно: single/ensemble на421validation
структуре плюс invalid-input, logistic на всех406ранее сохранённых прогнозах.
Это проверка независимости serving от dataset-кэшей, не security sandbox.
CPU/GPU0 drift максимум1.49e-7 при допуске1e-5. Native/Hub/agent маршруты
для всех трёх пакетов выполнены успешно.

Новые операции агента: `bbb.train`, `bbb.controls`, `bbb.ensemble`, `bbb.assess`,
`bbb.bundle.export`, `bbb.bundle.verify`, `bbb.linear.export`; существующий
`model.predict` принимает новые model/bundle schemas.

## Права и следующие действия

Дополнительные источники/веса не скачивались. Данные наследуют source-specific
LOCAL_USE из `LICENSES/data_registry.csv`; новые веса и все payloads остаются в
игнорируемом `artifacts/`. Экспорт не выдаёт права на публикацию производных весов.
Публичных загрузок, push и commit не выполнялось.

Этот BBB-этап закрыт как воспроизводимый отрицательный neural-quality результат
с рабочими локальными inference-пакетами. Он не закрывает независимую оценку
всего ADMET, остальные endpoints и права для релиза. Следующие улучшения
разрабатываются на TRAIN/development; текущий test уже оценён. Для независимого
подтверждения нужен новый заранее зафиксированный источник/когорта.
Для полезного локального BBB-прогнозирования доступен logistic baseline;
продвигать текущий MLP как улучшение относительно него нельзя.
