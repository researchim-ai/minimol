# Два новых семейства собственных моделей: Protein и CDS

3 декабря2026 реализованы два новых backend и выполнены **шесть реальных обучений
с нуля**: по три фиксированных seed11/29/47 на задачу. Для обеих задач есть
сохранённые веса, controls, отдельная assessment, native inference и agent tools.
Это два узких исследовательских продукта; вся универсальная серия ещё не завершена.

## Protein: экспериментальный GB1 fitness

Источник — один assay `SPG1_STRSG_Wu_2016` в официальном ProteinGym/HF,
revision `1ea2aa10a328cc085b64328e790c54755fe32b10`. Исходная работа:
[Wu et al.,eLife2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4985287/).
Из смешанного23MB shard после проверки publisher SHA оставлены только GB1 строки;
смешанный временный файл удалён, clinical shards и авторские веса/код не скачивались.

**149360 мутантов**; WT исключён из официальной processed mutation table. До fit
устранено расхождение с149361 профилированным вариантом в статье через pinned
официальный assay reference, а не произвольное ослабление QC. Все мутации
восстановлены и сверены с полными mutated_sequence. Четыре изменяемые позиции
в448AA reference —265/266/267/280, соответствующие39/40/41/54 в домене GB1.
Используется исходный processed DMS_score без silent log/clip/imputation.
Импутированный supplementary file2 исходной работы не используется.

Train120249/322contextgroups,validation13399/36groups,test15712/42groups.
Hash split блокирует пару аминокислот в доменных позициях40/41 целиком: одинаковая
пара не встречается в разных ролях. Это обобщение на новые двухпозиционные
контексты **одного белка**, не heldout-protein/family и не official ProteinGym CV.
QC источника видит labels для проверки корректности; fit/selection используют
только train/validation. Test targets отдельно и впервые оцениваются после lock
всех моделей и сохранения всех candidate/control predictions.

Модель:80positional one-hot features→128→64→1, LayerNorm/SiLU/dropout0.1,
**19073 параметра**. Train-only target standardization, MSE, AdamW0.001,
weight decay0.001,batch8192,до60epochs;selection validation Spearman,затем MAE.
Controls: additive Ridge81parameter и pairwise Ridge2481parameter; fixed alpha1/10.
Никаких teacher, pretrained encoder или дополнительных обучающих данных.

На нашем test, в исходных DMS_score единицах:

- Mean of three single-model MAE: **0.072973**; Spearman **0.479488**.
- Fixed equal-mean ensemble, **57219 параметров**: MAE **0.066285**,
  RMSE0.224043, Spearman **0.517282**.
- Additive control: MAE0.143253,RMSE0.304731,Spearman0.476565.
- Pairwise control: MAE0.112924,RMSE0.247404,Spearman0.327931.

Ensemble MAE на41.30% ниже pairwise control и на53.73% ниже additive.
Descriptive context-cluster bootstrap CI95 ensemble-minus-control MAE:
pairwise[−0.056686,−0.036847],additive[−0.084118,−0.071011]. Это интервалы
по42контекстам, не подтверждение на других белках или внешнее SOTA-сравнение.

Результаты **не одинаковы по всем метрикам**: seed11 MAE0.042269 лучше ensemble,
но его Spearman0.469051 ниже additive. Остальные seed сохранены; лучшая по test
модель не выбиралась. Три single и заранее заданный ensemble доступны отдельно.
Seed disagreement ensemble — не калиброванная биологическая uncertainty.

Веса: `artifacts/protein_gb1_v1/seed{11,29,47}`; canonical ensemble:
`artifacts/protein_gb1_v1/ensemble_final`. Ранний wrapper сохранён с source snapshot;
финальная сборка отличается удалением неиспользуемого импорта, не подбором весов.
Фиксированный test report: `artifacts/protein_gb1_v1/assessment/report.json`.
Raw download/QC/protocol/native validation и ensemble replay сохранены рядом.

Inference records содержат `assay_id: SPG1_STRSG_Wu_2016` и ровно одно из:
`amino_acids` — четыре аминокислоты в указанном порядке; либо `sequence` — полный
448AA reference с изменениями только в этих четырёх позициях. Другие изменения
или другая assay отклоняются. Output — experimental-fit estimate, не p(binding)/Kd.

## CDS: реальные RefSeq annotations по обеим цепям

Narrow source review: `LICENSES/RefSeq_CDS_Pilot_Review.md`.
Загружены только FASTA/GFF для двух сборок, около3.4MB сжато:

- Train/development: B.subtilis168,GCF_000009045.1,NC_000964.3,4215606bp.
- Transfer: B.licheniformisDSM13,GCF_000011645.1,NC_006270.3,4222597bp.

Publisher checksum manifests закреплены по SHA256; MD5 каждого payload проверен,
локальные SHA256 записаны. Ни Carbon-A, ни синтетические teacher scores не используются.
Label — **референсная CDS-аннотация**, включая её возможные вычислительные ошибки,
не независимое wet-lab измерение для каждого основания.

GFF1-based inclusive→0-based half-open преобразование проверено; плюс/минус
независимы и могут перекрываться. Phase и contig проверяются, нестандартные или
выходящие за chromosome интервалы не обрезаются молча. Кодовый алфавит5каналов,
unknown bases и края window исключаются из loss/evaluation.

Train/validation — неперекрывающиеся регионы первого chromosome,75% cut с gap.
CDS-parent, пересекающий границу, удалён вместе с контекстом: quarantine
[3156664,3165990). Exact1024bp window overlaps между ролями отсутствуют.
Это не homology/gene-family split. Второй вид полностью исключён из fit и
selection; для transfer заранее задан систематический шаг8192bp, не фильтр по labels.

В canonical `artifacts/cds_reference_v1/data_v2`:
train3082windows,validation1025windows,transfer516windows. Окно1024bp,
convolutional edge guard129bp, valid center766bp. Transfer содержит395256
valid center bases на цепь, не оценку всего второго genome.
Две цепи дают два correlated annotation labels на основание, не два эксперимента.
Первый dataset prototype с edge128 сохранён, но **не использовался для fit**.

Архитектура — собственный existing MinimolCDS dilated CNN с overrides
channels32,blocks6,dropout0.05: **39298 параметров**, nominal convolutional RF259bp.
GroupNorm использует окно; RF259 не утверждается как строгая независимость от
window-normalization. Inference принимает полные1024bp, возвращает две probability
карты и valid_mask, включая unknown-base mask.

Три fixed seed,30epochs,batch64×1024bp,AdamW0.001/wd0.001,BCE по masked independent
strands,selection validation macro MCC,threshold0.5 фиксирован. Максимум120сек/seed;
фактические fit walltimes около12сек/seed. Это не время всего этапа подготовки/оценки.
Controls — train-only constant и smoothed7-mer conditional probabilities
(32770parameters), оба используют те же train masks.

На sampled second-species transfer, macro означает среднее двух strand metrics
по всем valid center nucleotides, а не среднее по genes/windows:

- Seed11: F1 **0.947728**, MCC **0.906877**.
- Seed29: F1 **0.930962**, MCC **0.876143**.
- Seed47: F1 **0.929540**, MCC **0.873893**.
- Fixed3member ensemble, **117894 параметра**: F1 **0.944096**, MCC **0.899910**.
- 7mer control: F1 **0.472573**, MCC **0.183583**.
- Constant: F1/MCC0 при предзаданном threshold0.5.

Все модели/control predictions и lock сохранены перед decode transfer labels.
Test-based threshold/calibration/seed selection не выполнялись. Более сильный
singlepoint не превращался в выбранный после test релиз. Source annotation QC
при подготовке видит GFF; это не неизвестный биологии закрытый benchmark.

Это **не** сравнение с Carbon-A/Prodigal/опубликованными gene finders и не SOTA.
Модель не выдаёт exon structure, start/stop/phase-consistent gene models или GFF.
Нужны дополнительные clades, homology audit, boundary/decoding и сильные внешние
контроли для утверждений о полноценной аннотации генов.

Веса: `artifacts/cds_reference_v1/seed{11,29,47}`; ensemble:
`artifacts/cds_reference_v1/ensemble`. Test report:
`artifacts/cds_reference_v1/assessment/report.json`.
CPU/GPU validation replay всех трёх укладывается в1e-5; native ensemble на516
transfer windows совпал с frozen assessment до7.95e-8, без чтения labels.

## Использование и воспроизведение

Обе семьи поддержаны общим `minimol.hub predict` и agent `model.predict`.
Versioned numerical runtimes `research_gb1.py`, `research_gb1_ensemble.py`,
`research_cds_data.py`, `research_cds_reference.py`, `research_cds_ensemble.py`
после этого receipt заморожены: улучшения — новым versioned runtime/протоколом,
не изменением старых вычислений или уже оценённых test cohorts.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub models
PYTHONPATH=src .venv/bin/python -m minimol.hub predict \
  artifacts/protein_gb1_v1/seed11 --input artifacts/inputs.jsonl \
  --out artifacts/new_predictions.json
PYTHONPATH=src .venv/bin/python -m minimol.research_domain_checks cds-verify \
  artifacts/cds_reference_v1/seed11
```

Agent tools: `protein.gb1.{prepare,controls,train,verify,ensemble,assess}` и
`cds.reference.{prepare,control,train,verify,verify-data,ensemble,assess}`.
GPU0 только при явном device cuda:0 у train; остальные операции CPU.
Планы и source recipes находятся в `configs/research/*gb1*`, `*cds_reference*`
и `configs/data/refseq_cds_pilot_v1.json`. Raw acquisition скрипты используют
проверяемые official bytes и не скачивают author weights/code.

Текущие catalog/registry/coverage — v15/v22/v4. 47logical registry entries включают
references/baselines/wrappers/placeholders: это не47готовых собственных продуктов.
Generic molecular/RNA DatasetSpec всё ещё не является общим protein/CDS adapter:
эти задачи имеют специализированные versioned builders и native validation.
Узкие source cards используют metadata_only для generic Hub, с явной ссылкой на
рабочий specialized backend; это не отсутствие их реальных данных/обучения.

Исходные synthetic-CDS метрики и все старые модели сохранены. Новые данные/веса
остаются в ignored data/artifacts; source rights LOCAL_USE, публикации и push нет.
Полная очередь — `configs/research/bio_next_stage_v8.json`, execution receipt —
`artifacts/portfolio_training_v1/status_final.json`. Bind/Precision/RetroRank/general Rank,
полезные bio-LLM/VLM и широкие independent-transfer/release checks ещё не завершены.

Проверки этапа: **237 профильных тестов**, Ruff и текущий index/worktree Git-hygiene
прошли. Agent-facing inference восьми новых вариантов на32inputs совпал с native
API без расхождений; CDS ensemble не изменил ни одного решения threshold0.5
на всех516transferwindows при переходе от float32 mean к API float64 mean.
History audit в этот этап не входит; его прежнее известное ограничение сохраняется.
