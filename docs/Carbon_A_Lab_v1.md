# Carbon-A в Minimol Lab

Carbon-A подключена как сторонний инструмент исследовательской лаборатории.
Это не наша собственная модель и не универсальная LLM: её native head предсказывает
CDS по каждому основанию эукариотической ДНК отдельно для двух цепей.
[Карточка автора](https://huggingface.co/HuggingFaceBio/Carbon-A-1.2B) описывает
контекст98,304bp, Apache-2.0 и отдельный pipeline полных gene models.

## Что реализовано

Единый backend: `src/minimol/carbon_lab.py`. Вход через `minimol-lab carbon`,
новый `minimol-carbon` после установки пакета либо
`PYTHONPATH=src .venv/bin/python -m minimol.carbon_lab`.
JSON-каталог с точными входами, выходами, метриками и статусами:
[carbon_a_tasks_v1.json](../configs/lab/carbon_a_tasks_v1.json).

Семь выполняемых задач:

1. `cds_tracks`: FASTA/JSON → вероятности CDS двух цепей, valid mask и BED-полосы.
2. `reference_benchmark`: сравнение с отдельным NPZ — F1@0.5, Brier, AUPRC, AUROC
   по каждому record; две цепи объединены при расчёте этих метрик.
3. `rc_consistency`: прямой и reverse-complement прогон, возврат координат и
   перестановка цепей; разность и RC-усреднённые треки с отдельной valid mask.
4. `context_sensitivity`: центральное ядро с окружением и без него, при одинаковой
   шестимерной фазе токенизации; сохраняется среднее изменение вероятностей.
5. `substitution_scan`: до32подстановок, точная проверка REF и равной длины ALT,
   локальные и общие изменения оценок. Индексы0-based внутри входного окна.
6. `pseudo_labels`: уверенные бинарные TRAIN-псевдометки с255ignore.
7. `hard_examples`: ранжирование1020bp TRAIN-блоков по Brier относительно отдельной
   разметки. Не меняет split и не переносит validation/test в TRAIN.

Также `prepare-reference` строит бинарную CDS-union из GFF/GFF.gz: переводит
1-based inclusive в0-based half-open, разделяет цепи, обрезает по границам окна.
Это не phase-aware exporter. Контроль исходной последовательности по оригинальной
assembly и homology audit выполняются отдельно; координатного совпадения мало
для заявления об отсутствии leakage.

## Готовый небольшой пример

Синтетический пример включён в конфиги исключительно для проверки интерфейса.
Его придуманные CDS-метки не являются биологическим бенчмарком.

```bash
minimol-lab carbon scenarios
minimol-lab carbon inspect --model /home/user/workspace/models/Carbon-A-1.2B --snapshot configs/lab/carbon_a_local_v1.json
minimol-lab carbon prepare-reference --input configs/lab/examples/carbon_a_demo.json --gff configs/lab/examples/carbon_a_demo.gff --out artifacts/carbon-demo-reference
minimol-lab carbon run --model /home/user/workspace/models/Carbon-A-1.2B --snapshot configs/lab/carbon_a_local_v1.json --input configs/lab/examples/carbon_a_demo.json --scenario reference_benchmark --labels artifacts/carbon-demo-reference/labels.npz --out artifacts/carbon-demo-benchmark
minimol-lab carbon verify artifacts/carbon-demo-benchmark
```

Для остальных сценариев тот же `run` с новым `--out` и другим `--scenario`.
`substitution_scan` дополнительно принимает
`--variants configs/lab/examples/carbon_a_substitutions.json`.
`hard_examples` требует `--labels`; `pseudo_labels` и `hard_examples` требуют
явный `split: train` в JSON. FASTA без метаданных не получает роль TRAIN автоматически.
Псевдометки: `--confidence 0.95` означает positive≥0.95, negative≤0.05, остальное255.

Для своих данных JSON имеет вид:

```json
{"records":[{"id":"window_01","reference_id":"NC_000000.1","reference_start0":12000,"split":"validation","sequence":"ACGTACGTACGT"}]}
```

`reference_id` и `reference_start0` нужны для соответствия исходному GFF;
по умолчанию это id и0. Массивы/BED/позиции замен локальны к входному окну,
ориентация всегда reference-forward. Для геномных координат добавить offset.
NPZ разметки содержит ровно ключи record IDs, массивы[2,length] из0/1,
сначала plus, затем minus. Метки подаются отдельным файлом, не в модель.
Объединённые strand-метрики нового CLI отличаются от macro-strand метрик прежних
gene screening-скриптов: сравнивать их численно напрямую нельзя.

## Контракты исполнения

Локальная модель:
`/home/user/workspace/models/Carbon-A-1.2B`; точный snapshot —
[carbon_a_local_v1.json](../configs/lab/carbon_a_local_v1.json).
Перед исполнением проверяются SHA256 весов и локальных custom-code файлов.
Snapshot включает документированный Transformers5 compatibility patch и исходный
GenerTeam revision; он не объявлен идентичным текущему HuggingFace main.
Новые веса не скачиваются и не копируются в Git. Используется native per-base
head, а не повторение шестимерных token scores на шесть оснований.

BF16/CUDA, SDPA, batch1. `--device cuda:0` по умолчанию; с
`CUDA_VISIBLE_DEVICES` это индекс видимой GPU. Контекст98,304bp, overlap6144bp;
в пересечениях усредняются valid вклады. Шестимеры сN и неполный последний
шестимер маскируются целиком. В npz значения вне valid_mask равны0 и не являются
отрицательным предсказанием; для RC-average нужно использовать rc_valid_mask.

По умолчанию суммарно≤196,608входных оснований/64records. `--max-bases` позволяет
явно увеличить предел до2,000,000; никакого тихого усечения. Контроли/варианты
требуют дополнительных forward, лимит входа не равен суммарному compute budget.
Проверка8GiB свободной VRAM — минимальное admission условие, не обещание, что
любой длинный контекст поместится. При нехватке памяти статус FAILED сохраняется;
автоматического перехода на другую GPU/другую точность нет.

Каждый новый output directory получает status, report с хешами/параметрами,
массивы, BED и manifest. `verify` проверяет payload локального run, не качество
биологической модели. Старые каталоги не перезаписываются. Source/input mutation
во время inference отвергается. Ни автоматического обучения, ни публикации нет.

## Сценарии с upstream gene pipeline

Native BED-интервалы — маска CDS, не exon/gene models. Полные структуры строит
локальный upstream pipeline: transition network, gene grammar/Viterbi и
confidence network. Эти три workflow перечислены отдельно как `upstream_pipeline`,
не как новые проверенные gene backends нашего CLI.

```bash
CUDA_VISIBLE_DEVICES=0 bash /home/user/workspace/models/Carbon-A-1.2B/annotation_pipeline/run_annotation.sh --input /absolute/path/genome.fna --model /home/user/workspace/models/Carbon-A-1.2B --output-dir /absolute/path/new_gene_run --gpu-count 1 --batch-size 1 --attn-implementation sdpa
bash /home/user/workspace/models/Carbon-A-1.2B/annotation_pipeline/run_evaluation.sh --prediction-prefix /absolute/path/new_gene_run/prediction --genome-dir /absolute/path/reference_genome
bash /home/user/workspace/models/Carbon-A-1.2B/annotation_pipeline/run_busco.sh --faa /absolute/path/new_gene_run/prediction.faa --lineage-path /absolute/path/busco_lineage
```

Это шаблоны для своих файлов, не команды, выполненные в текущем smoke.
Upstream требует отдельные decoder weights, compiler/numba и, для последней
команды, BUSCO/lineage dataset. По умолчанию отбрасывает records короче100kb;
для коротких контингов осознанно задать `--min-record-length`. Нестандартные
генетические коды требуют соответствующей `--codon-table`.

## Данные и разнообразие

Уже доступны ссылки/локальные пути к fungal TRAIN, Mycena development и
yeast eval/seen в data manifest, перечисленных в task catalog. Используемые
source notices остаются в [Carbon_Training_Data_v1](../LICENSES/Carbon_Training_Data_v1.md)
и [Basidio_Training_v7](../LICENSES/Basidio_Training_v7.md).
Модель Apache-2.0 не меняет лицензии исходных RefSeq-аннотаций.

Тот же интерфейс принимает свои FASTA/GFF для растений, позвоночных,
беспозвоночных и протистов. Новые корпуса этих классов не скачаны и их качество
здесь не измерено. Резервы Desarmillaria/Pseudomassariella не открыты; Mycena и
Coccidioides остаются development. Carbon training overlap записывается отдельно.
Изменение CDS score при замене не является доказанным эффектом на экспрессию,
патогенность, связывание или функцию белка.

Для обучения студента готовы masked targets; trainer/distillation experiment
не добавлен этим backend. LoRA — `planned`, а не существующий результат.
Следующий шаг собственной модели прежний: verified TRAIN-GFF, phase/boundary
supervision, затем bounded structured-head pilot. Carbon-A теперь можно
использовать как инструмент и сильный reference в этой же лаборатории.

## Проверка реализации

23unit/integration tests: семь задач, целостность run, TRAIN-only ограничения,
пересечения окон, RC-strand mapping, REF/ALT, inclusive GFF и clipped offsets.
Реальный GPU smoke всех семи задач:
`artifacts/carbon_lab_v1/all_scenarios_v2/report.json`; один2040bp ранее
использованный TRAIN-фрагмент,10forward,1,153,656,832параметра. Это проверка
исполнения, не независимый benchmark или доказательство качества семи задач.
