# Специализированное MPRA сравнение

2026-11-18. Источники: авторские `sjgosai/boda2` и `autosome-ru/human_legnet`.
Закреплённые revisions, MIT notices и исходники находятся только в ignored
`artifacts/specialist_sources_v1`. Полные hashes входят в protocol/execution plan.
Данные и внешние веса не добавляются в git.

## Почему другой evaluation split

Опубликованный Malinois обучался на исходном train, внутри которого мы выделили
inner train/development/calibration. Поэтому inference готового Malinois на inner
development не был бы честной оценкой обобщения. В checkpoint data_hparams
validation19/21/X и test7/13 указаны явно.

Benchmark использует только исходные validation19/21/X и200bp inserts.
Группировка консервативными пересекающимися интервалами и exact/RC проверкой
не обнаружила overlap с нашим train. После сортировки sequence_hash взято по
одному объекту на locus group:512calibration, следующие4096evaluation.
Calibration/evaluation группы не пересекаются. Official test7/13 не читается.
Авторский Malinois использовал19/21/X при разработке: этот benchmark не является
новым независимым test и не позволяет заявлять external SOTA.

## Malinois и Minimol

Авторский checkpoint:
`https://storage.googleapis.com/tewhey-public-data/CODA_resources/malinois_artifacts__20211113_021200__287348.tar.gz`.
Из архива читается только выбранный checkpoint, без extractall/запуска содержимого.
torch.load weights_only=True с единственным allowlist argparse.Namespace.
AST loader сохраняет авторский BassetBranched forward и custom layers; заменяет
неиспользуемую Lightning оболочку на nn.Module, исключает CLI-only imports.
Загрузка state_dict strict=True, measured4107183parameters. Loss-objects из
авторского source не меняют inference. Исторический model_hparams сохранён.

Input600bp: upstream200 +insert200 +downstream200, channel order A/C/G/T.
RC averaging полного600bp construct следует author load_malinois_model notebook.
Это явно зафиксированный вариант; другие upstream скрипты могут RC insert и
рефланкировать, такой вариант в данном результате не подменяется.

Сравнение с фиксированными seed11 Minimol699k/1M/2M, без переобучения/выбора seed
по новому benchmark. Основные метрики — macroMAE и per-assay Pearson/Spearman.
Для вторичного Brier всем моделям fit temperature по одной512cal части; Malinois
дополнительно fit per-assay residual scale там же. Значения original frozen
Minimol calibration не выдаются за common-calibration score.

Первый result: `artifacts/specialist_benchmark_v1/malinois_comparison/result.json`.

- Malinois: macroMAE0.367347, Brier0.076615.
- Minimol699k: macroMAE0.435724, Brier0.089661.
- Minimol1M: macroMAE0.426122, Brier0.087534.
- Minimol2M: macroMAE0.425974, Brier0.087746.

Malinois сильнее в этом benchmark. Его training budget/exposure и transfer
pretraining отличаются от наших20epoch runs, поэтому это comparison готовых
моделей, не controlled architecture ablation. Уменьшение parameter count само по
себе не оправдывает claim «та же точность» или inference speedup. Walltime в result
включает загрузку/калибровку и не является чистым latency benchmark.

## Human LegNet

Загружается настоящий авторский model.py, не TinyScreen recipe с именем legnet.
Авторские defaults:stem64,kernel11,blocks80/96/112/128,kernel9,expansion4,pooling2.
Последний scalar output заменён явной joint3assay Linear256→3; measured1322979params.
230bp inputs: авторские21upstream + insert paddedN до200 +9downstream.
N имеет zero4channel encoding, truncation запрещён. RC augmentation train и
insert-RC averaging evaluation; при коротких sequences RC учитывает actual length.

Свежий seed11 на нашем полном inner train, maskedMSE rawlog2FC; checkpoint selection
inner-development MAE, calibration inner-cal only.20epochs/patience5,AdamW3e-4/cosine,
bf16/batch128. Это адаптация architecture и общий bounded режим, не точное
воспроизведение авторского OneCycle/shift/single-task режима и не fully tuned best.

Сначала2epoch profile:≤600s,peak<20GiB. Admission прогнозирует full20epochs с20%
запасом и резервирует600s на финальную оценку. После PASS full run и тот же
512/4096 chromosome benchmark запускаются автоматически. Весь новый requested
specialist stage ограничен3GPUh наGPU1; R1 старый budget не сбрасывается.

## Проверка и продолжение

`artifacts/specialist_benchmark_v1/execution/status.json` и `coordinator_process.json`
содержат состояние. Не дублировать job. Tests проверяют actual strict loading,
RC/padding invariance, bit-exact CPU resume с augmentation RNG. Frozen inputs не
менять; отрицательные результаты сохранять. Дальше сравнить HumanLegNet, затем
обоснованно планировать matched training/pretraining или distillation Malinois
в компактную модель. Эти улучшения ещё не обучены и не доказаны.
