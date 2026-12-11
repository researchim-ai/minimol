# Новый собственный GFP rank predictor: Fluoro85k

Обучена с нуля новая модель на85,377параметров, отдельно от Carbon-A и прежнего
GB1. Задача — ранжирование измеренной яркости вариантов GFP по последовательности
и известному reference context. Это research prototype, а не новый универсальный
protein predictor или подтверждённая победа в переносе.

## Данные и роли

Официальный ProteinGym revision1ea2aa10a328cc085b64328e790c54755fe32b10,
три Somermeyer2022 measured fluorescence assays. Исходная работа:
[Gonzalez Somermeyer et al.,eLife2022](https://doi.org/10.7554/eLife.75842).
Из89,426вариантов получены:

- 50,400TRAIN строк двух белков: D7PM05_CLYGR и Q6WV12_9MAXI.
- 5,516inner validation строк тех же двух белков.
- 33,510вариантов Q8WTC7_9CNID — целиком отложенный cold-protein cohort.

Внутри training proteins все варианты с одинаковым набором изменённых позиций
попадают в одну роль: первые64бита SHA256(`fluoro_v1:assay:[sorted positions]`)
по модулю10;0 — validation. Замены аминокислот не меняют роль position-set группы.
Это не holdout отдельных позиций и не independent mutant-family benchmark.
Все исходные reference/mutant sequences реконструированы точно, publisher row
counts совпали, exact full sequences между ролями отсутствуют. Все три reference
относятся к родственным GFP из одной работы; семейства и лаборатории не разделены.
Global alignment audit при match2/mismatch−1/gap−2 даёт identity примерно24–44%
по парам. Это описание алгоритма, не структурное доказательство независимости.

Быстрые Range-probes оказались неудачными: footer превысил200KBлимит, полный
ID-column probe остановлен. Вместо дальнейших сетевых проб скачаны пять pinned
DMS-substitution shards,110,542,843байта суммарно, по SHA256/размерам из HF API.
В работу входят только строки трёх выбранных assays; clinical shards, author
code/weights и другие experimental tasks не используются. Снимки неудачных
discovery scripts сохранены локально в artifacts/fluoro_transfer_v1/discovery/.
Воспроизводимый fetch теперь использует checked-in manifest, не требует discovery.

[Пути, URL, SHA и размеры](../configs/data/fluoro_transfer_v1.json),
[записанные условия/атрибуция](../LICENSES/Fluoro_Transfer_v1.md).
MIT declaration ProteinGym distribution, CC-BY article и отдельный GPL-3 author
repository не смешиваются в одну Apache-лицензию. Авторский код не импортирован.
Данные не входят в Git и не загружены публично.

## Один заранее заданный эксперимент

Конфигурация: `configs/research/fluoro_transfer_v1.json`.601shared features:
счётчики замен20×20, состав WT/variant,16relative mutation-position bins,
семипозиционный WT-context вокруг замен и5скаляров числа/расстояния мутаций.
MLP601→128→64→1 с SiLU/dropout. Нет pretrained encoder, MSA, teacher или
protein-ID-specific head. Все последовательности используются без cropping.

TRAIN-only mean/std; target — empirical-CDF percentile отдельно по TRAIN каждого
assay. Внутренние validation targets не определяют CDF. Checkpoint выбирается
по macro Spearman относительно исходных raw scores двух inner-validation
assays, не по cold protein. Одно seed11,600updates, balanced batches2048,
AdamW0.001/weight_decay0.0001,clip5; максимум120секунд fit.

Controls на тех же TRAIN данных/признаках: negative mutation count,
Ridge alpha10 и ExtraTrees64/maxdepth12/minleaf8/maxfeatures0.5. Заранее
заданные controls, не подобранные по cold scores. Фактический neural fit записал
600updates и около1.23s на GPU0; control fit около26.86s на CPU2threads.
Это время данного запуска, не гарантированный speed benchmark.

## Полученные результаты

Внутренняя validation, mean per-assay Spearman:

- Neural **0.866511**; отдельно0.865831/0.867191.
- ExtraTrees **0.717773**.
- Ridge **0.685114**.
- Negative mutation count **0.375020**.

По объявленному критерию выбран neural checkpoint update600.
На целиком отложенном Q8WTC7 белке:

- Neural **0.336866**.
- ExtraTrees **0.340287**.
- Ridge **0.290161**.
- Negative mutation count **0.247830**.

Внутри двух исходных задач neural заметно лучше controls. Перенос слабее и
**neural не превосходит ExtraTrees по точечной cold-оценке**. Разница−0.003421
не сопровождается заявлением о статистической значимости; один белок не даёт
межбелковый confidence interval. На этой стадии нет преимущества над другими
опубликованными protein models и нет независимого лабораторного подтверждения.
Cold cohort теперь consumed; не превращать дальнейший подбор по нему в новый test.

Cold numeric targets запрошены кодом после сохранения selected weights и
предсказаний всех четырёх методов. При этом Arrow filters не являются byte-level
изоляцией labels смешанных row groups: такая гарантия явно не заявляется.
Использования cold labels в fit/checkpoint selection нет.

## Проверки и применение

Сохранённые validation/cold Spearman независимо пересчитаны через rankdata и
correlation.32cold feature vectors точно воспроизведены из reference+mutant.
Native CPU inference совпала с исходными CUDA predictions с max error
2.384185791015625e−7. Фиксированные controls технически переобучены для export
проверки; их validation predictions воспроизведены точно, portable numerical
arrays сохранены. Повторный аудит использует проверенные cached control arrays;
это не новые научные эксперименты/HPO. Первый verifier snapshot сохранён локально.
24релевантных теста покрывают новые признаки/QC/градиенты/inspect и старую серию.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.lab fluoro inspect
PYTHONPATH=src .venv/bin/python -m minimol.lab fluoro predict --input artifacts/fluoro_transfer_v1/example.input.json --out artifacts/my-fluoro-predictions.json
```

Вход — список точных полей `assay_id` и `mutated_sequence` для одного из трёх
поддерживаемых reference contexts; совпадающая длина и canonical amino acids.
Ответ — `rank_score` в uncalibrated relative-brightness-rank units и cold flag.
Это не вероятность, absolute fluorescence, clinical effect или экспериментально
подтверждённое улучшение новой последовательности. Пример содержит последовательности,
а не истинные numeric labels. Public source notices сохранены в bundle.

Пакет: `artifacts/fluoro_transfer_v1/run/bundle`; локальный research archive
`artifacts/fluoro_transfer_v1/minimol-fluoro85k-research-v1.tar.gz`.
В default own-series v2 этот новый prototype не добавлен как подтверждённый эксперт.
Own eligible weights Apache-2.0; исходные условия остаются отдельными.
Native installed-wheel check повторяет inference без доступа к checkout source/
configs/rawdata и без Carbon imports. Зависимости из текущего venv: clean dependency
installation на новой машине не заявлена. Итоги в execution_report.json.

## Воспроизведение

```bash
PYTHONPATH=src:scripts .venv/bin/python scripts/fetch_fluoro_v2.py
PYTHONPATH=src .venv/bin/python -m minimol.fluoro_data --out artifacts/new-fluoro-data
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/train_fluoro_v1.py --data artifacts/new-fluoro-data --out artifacts/new-fluoro-run
```

Новые каталоги обязательны. Сохранённые receipts не перезаписываются. Это
воспроизведение известного пилота, не новая слепая оценка на consumed cohort.
Следующий этап — источник с дополнительными белками/другой работой, заранее
замороженный внешний holdout и проверка устойчивости feature representation.
Текущий cold assay не использовать для подбора и объявления нового выигрыша.
