# Автономный inference, восстановленные модели и исследовательские сессии

3 декабря 2026 закрыт следующий рабочий этап. **Это не завершение всех модельных
семейств:** новые Protein/Bind/CDS/Precision/RetroRank/Rank и полезные био-LLM/VLM
по-прежнему требуют своих данных, протоколов и обучения. Точная оставшаяся
очередь — `configs/research/bio_next_stage_v7.json`.

## RNA можно использовать отдельно от обучения

Подготовлены два локальных inference-only пакета:

- `artifacts/rna_inference_v1/single`: 62 753 параметра, 264 430 bytes.
- `artifacts/rna_inference_v1/ensemble`: три фиксированных участника, суммарно
  188 259 параметров, 777 150 bytes.

Внутри только `inference.py`, `manifest.json`, TRAIN normalization и чистые
state_dict весов. Нет optimizer, initialization/checkpoint файлов, validation
predictions, raw data или ссылок на обучающие папки, необходимых для serving.
Manifest сохраняет происхождение через hashes и статус LOCAL_USE. Это локальные
пакеты; право на публикацию ими не устанавливается.

Новый `minimol.rna_inference` зависит только от Python/PyTorch. Он сохраняет
нашу masked GroupNorm, направленный right-aligned ACGT input и все 25–100 nt.
Другую assay/chemistry нельзя молча подставить: требуется точный `assay_id`.
Недопустимые буквы/длина не исправляются и не обрезаются.

На 304 технических последовательностях всех допустимых длин предсказания обоих
пакетов совпали с frozen runtime: max absolute error **0**. Обе копии затем
выполнены вне репозитория через isolated Python `-I`, без установленного Minimol,
с совпадением на дополнительных 32 inputs. Biological test labels не открывались;
это проверка переноса вычислений, не новое подтверждение качества модели.

CPU, два потока, прогретая загруженная модель, 10 повторов, encoding включён:
median batch1 примерно **0,319 ms** single и **0,844 ms** ensemble. Загрузка весов
в эти timings не входит; это локальное измерение, не обещание для любого CPU.
Отчёты: `artifacts/rna_inference_v1/*_cpu_benchmark.json`.

Автономный запуск из любой директории:

```bash
python /absolute/path/to/bundle/inference.py /absolute/path/to/bundle \
  --input /absolute/path/to/records.json --out /absolute/path/to/predictions.json
```

`records.json` — JSON list с `sequence` и
`assay_id: GSM4084997|HEK293T|eGFP|chemistry_inferred_unmodified_U`.
Output не перезаписывается. API возвращает prediction в `ribosomes_per_mRNA`.
Bundle проверяет allowlist и hashes файлов до загрузки `weights_only=True`.

В репозитории общий Hub принимает те же пакеты:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub predict \
  artifacts/rna_inference_v1/single \
  --input artifacts/your_inputs.jsonl --out artifacts/your_new_predictions.json
```

У Hub вход JSONL, у автономного script — JSON list. Для воспроизведения экспорта:
`python -m minimol.research_rna_bundle export configs/research/rna_bundle_single_v1.json --out artifacts/new_bundle`.
Также доступны `verify BUNDLE` и `benchmark BUNDLE --out artifacts/new_timing.json`.

## Edit и lentiMPRA восстановлены

Три собственных исторических checkpoint восстановлены в чистые inference state_dict
без optimizer и добавлены в `configs/hub/model_series_v20.json`:

- `minimol-edit-map-910k-v1`: 909 792 параметра.
- `minimol-edit-paired-905k-v1`: 904 544 параметра.
- `minimol-lentimpra-context-894k-v1`: 893 918 параметров.

Рабочие папки: `artifacts/model_recovery_v2/{edit_map,edit_paired,lentimpra}`.
Они поддерживают `hub predict` с явным известным biological context. Для Edit
нужны reference_id/reference_sequence/position_zero_based/alt_index; для lentiMPRA
— sequence/context. Необработанный residual scale Edit не называется
калиброванной вероятностью или epistemic uncertainty. lentiMPRA использует
среднее direct/RC, как старый benchmark.

Полностью воспроизведены **4 302 + 4 302 + 13 107** ранее сохранённых predictions.
Из исходных parquet читаются только inputs, IDs и split; экспериментальные
`delta/activity/pair_activity` не запрашиваются. В npz читаются IDs и mu,
не массив y. Новых метрик качества и выбора checkpoint нет.

Найдена важная численная деталь: старый GPU inference использовал default
cuDNN TF32 при FP32 linear. Полностью FP32 CPU отличается от старых predictions
до 0,000113 у paired Edit и 0,000965 у lentiMPRA; эти строгие неудачные replay
сохранены в `artifacts/model_recovery_v1`, не удалены и не переименованы в PASS.
При исходном GPU0 режиме, **без изменения допуска 1e-5**, max error:
map **3,33e-10**, paired **9,05e-9**, lentiMPRA **0**. GPU1 не использовалась.

Полный provenance и результаты: `artifacts/model_recovery_v2/replay_summary.json`.
Повтор GPU-mode проверки — `python -m minimol.research_legacy_replay CONFIG --run RUN --out artifacts/new_replay.json`;
это явный native GPU0 маршрут, не автоматическая GPU операция агента.
Прежние ограничения one-seed/assay/family и NOT_READY для публичного релиза
остаются. Это восстановление собственных моделей, не три новых обучения.

Tox21 single/трёхseedный raw ensemble также прошли native replay на четырёх
технических структурах; 12 outputs, probability replay error 0. Новый fit и
official test не выполнялись. Receipt: `artifacts/model_recovery_v1/tox21_reuse.json`.

## Сессии внешнего исследовательского агента

Новый `python -m minimol.research_sessions` поддерживает `create`, `start`, `run`,
`inspect`, `resume`, `cancel`. Plan содержит typed tool requests, DAG dependencies,
bindings на declared output родителя, общий wall budget и лимит попыток.
Произвольной shell-операции и actor/REINFORCE нет.

Каждая попытка — отдельная папка. Сохраняются plan/runtime/input identities,
статус, затраченное время, request/stdout/stderr и receipt/output hashes. Один
writer защищён flock. Успешные задания при resume не повторяются; изменённые
артефакты/входы/код вызывают ошибку. Прямые path inputs hash-pinned; это не
универсальный transitive dependency resolver и не security sandbox.

Перед dispatch резервируется полный timeout: crash не обнуляет бюджет. После
нормального завершения списывается фактическое время. Если worker умер после
готового успешного receipt, resume проверяет его и восстанавливает SUCCEEDED
без повторного fit. Неуспешная dependency блокирует дочернее задание, сохраняя
возможность независимых шагов. Cancel кооперативный: текущий bounded job может
дойти до завершения/timeout. Start подтверждает запуск; конечный статус проверяется
через inspect. Для detached worker нужен host, сохраняющий фоновые процессы.

На реальных локальных данных/весах пройдены обе цепочки:

1. Lipophilicity: verify data → profile → fixed CPU baseline → 32 inference records.
   Четыре задания, около 2,16 s суммарного job walltime. Baseline fit — технический
   end-to-end пример, не новый научный выигрыш; test не используется.
2. RNA: frozen-weight export → verify → CPU timing. Три задания, около 3,85 s.

Повторный resume обеих цепочек добавил **0** попыток. Асинхронный host worker
проверен на первой цепочке; вторая выполнена foreground. Receipt:
`artifacts/research_sessions_v1/acceptance.json`.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.research_sessions create \
  configs/research/session_rna_package_v1.json --out artifacts/new_session
PYTHONPATH=src .venv/bin/python -m minimol.research_sessions run artifacts/new_session
PYTHONPATH=src .venv/bin/python -m minimol.research_sessions inspect artifacts/new_session
PYTHONPATH=src .venv/bin/python -m minimol.research_sessions resume artifacts/new_session
```

Вместо foreground `run` можно использовать `start`; `start --resume` запускает
продолжение в фоне. Code identity консервативно закрепляет все src/minimol Python
файлы: при изменении реализации нужна новая сессия.

## Следующие семейства и текущий реестр

Registry v20 содержит 39 записей, включая references/baselines/wrappers и четыре
PLANNED placeholders; это не 39 готовых продуктов. Новая coverage v2 учитывает
восстановленные веса и отдельные RNA пакеты. Hash audit не заменяет native replay,
а native replay не является независимым biological benchmark.

Для Protein выполнен metadata review официального ProteinGym/HF (pinned revision),
без скачивания shards и без допуска в training. HF storage partition `train`
нельзя принимать за наш supervised split. Конкретный assay, его upstream terms,
мутации/reference и протокол должны пройти review. Подробнее:
`LICENSES/ProteinGym_Metadata_Review.md`.

Для остальных направлений в v7 указаны конкретные зависимости: measured multitarget
assays для Bind; реальные FASTA/GFF для CDS; verifier и train-only options для
RetroRank; matched drug/WT/mutant пары для Precision; preference protocol для Rank;
оценённый SFT эксперимент для LLM и paired images/backend для VLM. Эти модели
не созданы путём переименования существующих экспериментальных артефактов.

Веса/raw data остаются в ignored artifacts/data; публикации и push нет. Условия
LOCAL_USE не изменены. Общий execution receipt: `artifacts/research_completion_v1/status.json`.

Проверки этапа: **223 профильных теста**, Ruff и текущий index/worktree Git-hygiene
прошли. Общий agent-facing `model.predict` проверен на обоих RNA пакетах и всех
трёх восстановленных моделях: 56 inputs, совпадение с native API без расхождений.
History audit в этот этап не входит; его прежнее известное ограничение сохраняется.
