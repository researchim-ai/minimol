# Собственная компактная серия: RNA и CYP

Собран отдельный локальный пакет собственных моделей, без Carbon-A и без
обязательного research runner. Это переносимая упаковка ранее обученных моделей,
не новое обучение и не новое доказательство качества.

## Состав и размеры

Три семейства архитектур/задач, девять endpoint/context задач,18профилей inference:

- **RNA MRL, Sugimoto:** одна задача, single20,633параметра или фиксированное
  среднее трёх seeds61,899параметров.
- **RNA stability:** human/mouse aggregate PC1, две задачи с общими весами;
  single24,762 или ансамбль74,286параметров. Вход требует настоящей splice track.
- **CYP:** шесть отдельных substrate/inhibitor задач для CYP2C9/2D6/3A4;
  single207,217 или ансамбль621,651параметр на endpoint.

Профили single/ensemble и два species-профиля не считаются новыми архитектурами.
Физически хранятся24seed-сети и3,866,091параметр:3MRL+3shared stability+18CYP.
Размер файлов пакета около18.5MB; gzip-архив около14MiB. Human/mouse не дублируют
stability weights. В архиве нет Carbon, raw train/test таблиц, optimizer states
или pickle estimators. Есть ранее проверенные input/prediction примеры и notices.

Пути:

- `artifacts/own_series_v1/package/` — готовые модели, registry, примеры и manifest.
- `artifacts/own_series_v1/minimol-own-rna-cyp-v1.tar.gz` — локальный архив.
- `artifacts/own_series_v1/dist/minimol-0.1.0-py3-none-any.whl` — собранный runtime.
- `configs/models/own_series_v1.json` — версия определения18профилей в исходниках.

Это локальные подготовленные артефакты: публичная загрузка не выполнена, Git
содержит код/реестр/документацию, а не веса или реальные RNA input examples.

## Общий интерфейс

```bash
minimol-lab series list --root artifacts/own_series_v1/package
minimol-lab series verify --root artifacts/own_series_v1/package
minimol-lab series inspect mrna-single --root artifacts/own_series_v1/package
minimol-lab series inspect stability-human-single --root artifacts/own_series_v1/package
minimol-lab series inspect cyp3a4_veith-single --root artifacts/own_series_v1/package
minimol-lab series predict cyp3a4_veith-single --root artifacts/own_series_v1/package --input artifacts/own_series_v1/package/examples/cyp3a4_veith-single.input.json --out artifacts/my-cyp-predictions.json
minimol-lab series examples --root artifacts/own_series_v1/package --out artifacts/my-series-check
```

Эквивалент без console entrypoint:
`PYTHONPATH=src .venv/bin/python -m minimol.own_series ...`.
В установленном wheel: `python -m minimol.own_series ... --root /path/to/package`.
Пакет содержит собственный registry.json и не требует checkout/configs для работы.
Новый каталог output обязателен; старые предсказания не перезаписываются.

`list` показывает задачи, контексты, число активных параметров, пути и presence
локального manifest. Presence не означает проверенную пригодность модели.
`inspect` и `verify` проверяют байты/контракты без tensor deserialization;
`inspect` также возвращает JSON Schema native input, context и ограничения.
При `predict` проверяется точное соответствие endpoint/species выбранному профилю.
Сохраняются native units, порядок строк и CYP valid_structure/fallback flags.

Общий prediction JSON содержит profile_id/task_id/context, число моделей и
активных параметров, hash manifest и hash канонического input payload, затем
native prediction records. Кодирование и preprocessing вызывают существующий
замороженный native runtime, а не переобученный или переписанный аналог.

CYP-пример с пустым SMILES специально проверяет поведение native runtime:
`valid_structure=false`, `fallback=fixed_train_positive_prior`. Такая строка
не становится валидной молекулой и её вероятность не является химическим выводом.

## Установка и проверка переноса

С зависимостями NumPy/PyTorch и RDKit для CYP можно установить подготовленный
wheel и распаковать архив моделей в отдельный каталог. Пример для локальных файлов:

```bash
python -m pip install /path/to/minimol-0.1.0-py3-none-any.whl
mkdir /path/to/new-model-directory
tar -xzf /path/to/minimol-own-rna-cyp-v1.tar.gz -C /path/to/new-model-directory
python -m minimol.own_series verify --root /path/to/new-model-directory/minimol-own-series-v1
```

Wheel сборки0.1.0 содержит текущий код этого snapshot; это не новая публично
опубликованная версия PyPI. Hash wheel/архива записан в execution report.

`scripts/check_own_series_installed_v1.py` установил/проверил отдельный wheel target:
в изолированном parent interpreter source/config/rawdata исходного checkout были
запрещены audit hook, Carbon/Transformers/research imports были запрещены, все
Minimol module origins проверены внутри установленного target. Все18профилей
прошли численный replay с точными native metadata. CUDA была скрыта.
Зависимости использовались из существующего virtualenv: полная установка
dependencies на новой машине этим не подтверждена. Audit hook — контроль данного
теста переноса, не предлагаемая security sandbox для чужого кода.

## Качество и границы

- MRL — наблюдаемые регионы Sugimoto и явный экспериментальный context;
  не универсальная экспрессия и не подтверждённый cross-study transfer.
- Stability — species-specific aggregate PC1, не время полужизни в часах.
  Общий первичный критерий прошёл; вторичный выигрыш мыши отдельно не подтверждён.
- CYP — отдельные бинарные endpoints, не клинический риск, clearance или общий
  ADMET predictor. Потреблённые public tests не используются для нового HPO;
  общая победа над всеми controls/литературой не заявлена.

Model cards и SOURCE_NOTICE каждого native bundle сохранены без переписывания
результатов. Own weights Apache-2.0; исходные данные сохраняют свои notices/
CC-BY attribution. Native RNA примеры происходят из уже подготовленного release;
reference файлы содержат предсказания, не экспериментальные закрытые targets.

Проверено46релевантных тестов и два реальных CPU прогона по18профилей каждый
(source и installed wheel). Replay допускает≤1e-6при точных native metadata;
фактическая ошибка в текущих проверках0. Новых fit/test-assessment нет.
Итоги: `artifacts/own_series_v1/execution_report.json`.
Следующие семейства — поддерживаемые molecular properties, protein fitness и
regulatory activity — остаются отдельными кандидатами; в этот пакет они не включены.
