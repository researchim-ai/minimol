# Расширение измеренных данных стабильности: новая когорта

Подготовлены дополнительные измеренные белковые контексты для следующего
обучения. Старые веса и использованный12-белковый TEST не изменены. Нового
обучения и оценки нового TEST в этом этапе нет.

## Источник и условия

[RosettaCommons/MegaScale](https://huggingface.co/datasets/RosettaCommons/MegaScale),
ревизия `f27fb1f61a7e835a1c05aa7fd3c2ea9fbbdf8508`, курированный `dataset3`.
[Карточка закреплённой версии](https://huggingface.co/datasets/RosettaCommons/MegaScale/blob/f27fb1f61a7e835a1c05aa7fd3c2ea9fbbdf8508/README.md)
объявляет CC-BY-4.0. Атрибуция/условия: `LICENSES/MegaScale_Expansion_v1.md`.
Это данные того же исследования Tsuboyama2023, не независимой лаборатории.

Все прямые URL, bytes, SHA-256 и пути: `configs/data/megascale_expansion_v1.json`.
Скачан один Parquet **233,585,731bytes**, SHA-256
`02b805b7cecb2d895dabf249d9699745a6bd1161981c422302b7062267cbe14d`.
Локально: `data/raw/megascale_expansion_v1/dataset3.parquet`.
Авторские code/structures/weights и другие конфигурации не скачивались.
Просьба авторов зарегистрировать использование записана; формы не отправлялись.

## Воспроизводимая подготовка

```bash
PYTHONPATH=src .venv/bin/python scripts/fetch_megascale_v1.py
PYTHONPATH=src .venv/bin/python scripts/prepare_megascale_v1.py
PYTHONPATH=src .venv/bin/python scripts/check_megascale_v1.py
```

Fetcher проверяет hash/размер, ограничивает bytes/time/free space, не перезаписывает
изменённый cached payload. Preparation создаёт новую директорию эксклюзивно;
существующий результат не перезаписывается. Повторный запуск checker также требует
отдельного пути/версии результата, если прежняя verification уже существует.
Протокол/код/источник закреплены в `configs/research/megascale_expansion_v1.json`.
Новый протокол чтения численных targets применяется только после сохранения
всех input membership/role файлов.

Сначала прочитаны только name/sequence/mutation/WT_name/WT_cluster. Исходный
файл содержит607,839строк,412WT_name и130значений WT_cluster. Строгий контракт
подготовки:37–72AA,1–2несинонимичных замены, минимум50уникальных input-вариантов
на reference. WT нужен для metadata, но не становится примером с выдуманной
меткой. Indels, неподдержанные аннотации и выход за контракт исключаются;
причины и количества остаются в split audit, а не исправляются молча.

Реконструкция исходного reference выполнена обратным применением каждой
мутации. Один WT_name обязан иметь одну последовательность/WT_cluster.
Все404допущенных references согласованы.4071повторная variant-строка удалена:
для точной пары(reference_id,variant sequence) сохраняется **первая исходная
строка до просмотра targets**, без выбора лучшей метки или усреднения реплик.

## Пересечения и роли

Совместный граф включает новые references и все64ранее использованных контекста
ProteinGym. Объединяются одинаковый publisher WT_cluster и edit-similarity>=0.5,
где similarity=`1-Levenshtein_distance/max_length`. Любая новая компонента,
связанная с любым старым reference, полностью исключается из новой когорты.
Это защищает и от косвенной связи через другой белок/кластер.

- Исключены как связанные с прежней когортой: **161reference/261,337вариантов**.
- Остались **243fresh reference в59компонентах**.
- TRAIN: **219references/43компоненты/223,085вариантов**.
- Validation: **10references/8компонент/14,651вариант**.
- Новый TEST: **14references/8компонент/22,281вариант**, только входы.

Роли определены фиксированным hash компонентов, примерно70/15/15 по числу
компонент, не строк. Поэтому размеры по белкам/строкам неодинаковы. Крупнейшая
TRAIN-компонента содержит37references. WT_cluster — группировка поставщика;
это не автоматически подтверждённое семейство/независимая биологическая реплика.
Нельзя называть эти данные private/contamination-free benchmark.

Роли сохранены до явного численного запроса `ddG_ML` **только** для fresh
TRAIN/validation WT_name. Все237,736допущенных TRAIN/validation targets конечны.
Новый TEST-таргет не запрашивался и не сохранён. Arrow filtering/projection
смешанного Parquet не является byte-level isolation численного столбца.

Независимая проверка воспроизвела все521,354подготовленных входа (включая
quarantine), все237,736численных TRAIN/validation значений и проверила
cross-role reference similarity, отсутствие связей fresh→old, cluster membership
и точных variant-дубликатов между ролями. Accelerated Levenshtein через уже
установленный rapidfuzz3.13.0; есть эквивалентный Python fallback.

## Пути подготовленных данных

Директория: `artifacts/megascale_expansion_v1/prepared`.

- `split_lock.json`: references, компоненты, роли, overlap audit и исходные pins.
- `train.parquet`, `validation.parquet`: входы + raw continuous `ddg_score`.
- `train_inputs.parquet`, `validation_inputs.parquet`, `test_inputs.parquet`:
  только input/provenance, без targets.
- `excluded_prior_context_inputs.parquet`: входы quarantined references.
- `prepared.json`, `manifest.json`: размеры, контракт и SHA-256.

Raw `ddG_ML` не заменяется абсолютным `dG_ML` и не выдаётся за калиброванную
модельную оценку kcal/mol. Отдельная TRAIN-only sanity-проверка показала:
`Stabilizing_mut=True` в этих данных не эквивалентно просто `ddG>0`.
Поэтому из этого поля не придумывается бинарная задача; сохраняется исходный
непрерывный endpoint. Подробности: `train_annotation_sanity.json`.

Результат проверки: `artifacts/megascale_expansion_v1/verification.json`.
Сырые/подготовленные таблицы игнорируются Git; они не включены в модельный
пакет и не загружены публично. Старый portable96k остаётся доступен и неизменён.

## Следующее обучение

1. Зафиксировать рецепт до fit: обучить Ridge и компактную site-модель с нуля
   на fresh TRAIN; не инициализировать её весами, увидевшими новую validation.
2. Использовать raw continuous ddG, TRAIN-only нормализацию и явные веса
   reference/cluster. Считать macro-метрики по обоим уровням:219references
   не являются219независимыми семействами.
3. Сравнить standalone и count-router только на новой validation; сохранять
   все методы/seeds, не выбирать случайно удачный seed. Старый portable96k
   можно отдельно проверить как frozen transfer baseline с честным endpoint audit.
4. Заморозить модель/метрики/сравнения до одной оценки нового14-белкового TEST.
   Не читать TEST-targets в процессе подбора. Старый12-белковый TEST остаётся
   consumed и не используется для выбора новых улучшений.
