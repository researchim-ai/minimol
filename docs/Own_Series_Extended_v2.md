# Собственная серия v2: молекулы, RNA и GB1

Расширение [RNA/CYP-пакета v1](Own_Series_Runtime_v1.md) существующими собственными
моделями растворимости, BBB/logBB и GB1. Старые веса, frozen native runtimes,
архив v1 и прежний release v2 не переписаны. Нового обучения и test assessment
нет; это интеграция готовых экспертов и новые сценарии применения.

## Состав

6семейств задач,12task contracts,23single/ensemble профиля. Профили используют
общие или повторно упакованные веса и не являются23новыми архитектурами.

- RNA observed-region MRL:20,633параметра single,61,899ensemble.
- RNA aggregate stability PC1:24,762single,74,286ensemble; human/mouse используют
  общие веса, но разные явные контексты.
- Шесть CYP endpoints:207,217single,621,651ensemble на endpoint.
- Aqueous logS AqSolDB:381,634single,1,144,902ensemble.
- BBB/logBB joint screen:1,175,491параметр; неподтверждённый research candidate,
  без confirmed primary gain. Не входит в default molecule panel.
- Wu2016 GB1 fitness/ranking:19,073single,57,219ensemble; только исходный assay
  и четыре изменяемые позиции. Не универсальный protein predictor.

Joint BBB-профиль возвращает вероятность source BBB+ label и logBB вместе;
здесь это один task contract с двумя численными выходами. Поэтому число
контрактов не нужно интерпретировать как число отдельных endpoint метрик.

## Общий интерфейс и совместимость

```bash
minimol-lab series list --root artifacts/own_series_v2/package
minimol-lab series verify --root artifacts/own_series_v2/package
minimol-lab series inspect solv-single --root artifacts/own_series_v2/package
minimol-lab series inspect gb1-single --root artifacts/own_series_v2/package
minimol-lab series examples --root artifacts/own_series_v2/package --out artifacts/my-series-v2-check
```

Эквивалент: `PYTHONPATH=src .venv/bin/python -m minimol.own_series_v2 ...`.
В source checkout `series` теперь по умолчанию открывает v2. Явный
`--root artifacts/own_series_v1/package` сохраняет старый v1 интерфейс.
Вложенный `core/` — нетронутый пакет v1, со своим registry и manifest.
В source/model configs нет данных или весов; Git-клон без artifacts показывает
presence=false, а не объявляет модели доступными.

`inspect` проверяет native manifests, параметры и code/payload hashes без
загрузки тензоров и возвращает input schema. `verify` дополнительно проверяет
весь состав пакета. Численные вычисления используют существующий native runtime;
Solv/BBB/GB1 runtime импортирует проверенные helper definitions из исследовательских
модулей, но не запускает обучение или чтение raw datasets. Carbon не требуется.

## Сценарий 1: панель свойств молекул

```bash
minimol-lab series panel --root artifacts/own_series_v2/package --input artifacts/own_series_v2/package/examples/molecule-panel.input.json --out artifacts/my-molecule-panel.json
```

Вход — список объектов с точными полями `id` и `smiles`, уникальными непустыми
IDs;1..4096строк. По умолчанию single: растворимость плюс шесть CYP endpoints.
`--ensemble` включает соответствующие фиксированные средние трёх seeds.
Результат сохраняет исходный порядок/IDs и отдельные native outputs каждого
endpoint: значения, единицы, valid_structure и fallback/reason.

Недопустимый SMILES не удаляется. Solv возвращает явно помеченный TRAIN median,
CYP — помеченный TRAIN positive prior. Это не оценки свойств несуществующей
молекулы. У каждого endpoint собственная область применимости/датасет; общая
таблица не доказывает совместную применимость или пригодность вещества как лекарства.
Автоматического общего score или ранжирования drug suitability нет.

BBB добавляется только явным `--include-bbb-screen`; независимо от `--ensemble`
используется существующий BBB-single. В output сохраняется
`includes_unconfirmed_bbb_screen=true`. Для невалидных структур BBB возвращает
null probability/logBB с причиной. Неподтверждённый кандидат не переименован
в качественно подтверждённую модель.

## Сценарий 2: ранжирование вариантов GB1

```bash
minimol-lab series rank-variants --root artifacts/own_series_v2/package --input artifacts/own_series_v2/package/examples/gb1-ranking.input.json --out artifacts/my-gb1-ranking.json
```

Вход соответствует native GB1 contract: `amino_acids` — четыре аминокислоты в
исходных позициях, `assay_id=SPG1_STRSG_Wu_2016`. Доступен `--ensemble`.
Возвращаются исходные input_index/records, native score/units/flags и сортировка
по убыванию fitness; ties сохраняют порядок входа.

WT VDGV не входил в imported mutant TRAIN: этот флаг сохраняется, предсказание
WT не становится измеренным score. Seed disagreement ансамбля не является
калиброванной uncertainty. Перенос на другие белки/assays, pathogenicity или
experimental design validation здесь не получен.

## Проверки и локальная поставка

Все23профиля прошли CPU replay существующих примеров с0max абсолютной ошибкой,
из source и отдельно установленного wheel. У installed run проверены origins
модулей; чтение checkout/src/configs/data и импорты Carbon/Transformers/research
orchestrator были запрещены проверочным hook. Зависимости предоставил существующий
virtualenv; clean dependency installation этим не доказана.

Реально выполнены панели single и ensemble+optional BBB на двух валидных
молекулах и одной невалидной строке; проверены сохранение строки, flags, TRAIN
fallback и BBB null outputs. Реально выполнено ранжирование трёх GB1 вариантов.
Это functional acceptance, не новый биологический benchmark.

35релевантных тестов прошли: реестр v1/v2, native code/tensor guards, null/NaN/
bool replay, row preservation, BBB opt-in, stable ranking и старый runtime.
Предыдущие46тестов v1 остаются отдельным историческим результатом; числа
пересекающихся suites не складываются.

Артефакты:

- `artifacts/own_series_v2/package/` — package с notices, reports, примерами.
- `artifacts/own_series_v2/minimol-own-extended-v2.tar.gz` — около24MiB.
- `artifacts/own_series_v2/dist/minimol-0.1.0-py3-none-any.whl` — runtime snapshot.
- `artifacts/own_series_v2/execution_report.json` — проверки и SHA.

Архив только локально подготовлен, публичной загрузки нет. Own weights имеют
Apache-2.0; исходные условия и атрибуция сохранены в каждом native bundle.
Записанные archived/consumed-test ограничения остаются действующими. Нового
подбора на этих tests нет. Следующий научный шаг — заранее определённое расширение
protein fitness на несколько assays с protein/family split и source-specific
условиями; оно не подменяется текущей проверкой интерфейса.
