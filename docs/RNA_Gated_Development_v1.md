# Gated37k: улучшение компактной RNA-модели на development

2 декабря 2026. Получен новый собственный кандидат **37 153 параметра**.
На одной validation его MAE **0,291837** против **0,338759** у нашего
Optimus-style reference после тех же 30 эпох: **13,85% ниже**, модель
в **12,78 раза меньше**. Это development selection на одном seed, **не новая
независимая test-победа и не сравнение с опубликованными оригинальными weights**.

## Данные и фиксированный эксперимент

План до обучения: `configs/research/rna_development_protocol_v1.json`.
SHA плана/кода/данных в `artifacts/rna_development_v1/protocol_lock.json`.
Исходный parent — [author-style rank cohort](RNA_Author_Style_Benchmark_v1.md)
GSM3130435: 260k train, отдельный уже просмотренный test20k.

Из parent **train** заранее выделены первые20k по read-depth order в validation.
Это более глубокое покрытие, чем у оставшегося train, не случайный split;
оценка условна на таком design. Против validation и исходных test **inputs**
исключены train exact/Hamming1 neighbors: **113** строк. Осталось
**239 887 fit /20 000 validation**. Нет exact/Hamming1 overlap fit с protected
inputs, но нет произвольной homology/indel/sequence-family гарантии.
Исходные test labels/старые test scores не парсились. Хеширование sealed файла
не является использованием его targets для обучения.

Все модели fresh, без teacher/warm-start от прежних fit. Validation identities
раньше встречались в train старого исследования; новые runs не используют те
веса. Это явно development для выбора гипотез, не никогда ранее не просмотренный
источник. Labels — реальные assay MRL, не синтетические объяснения.
Источник/права: [review GSM3130435](../LICENSES/Sample2019_Rank_Benchmark_Review.md).
Нет новых загрузок, публикации или копирования внешнего кода/весов.

Матрица была задана до обучения и выполнена полностью:

- short40k: исходная архитектура,3эпохи — MAE **0,468074**, best3;
- long40k: та же архитектура,30эпох — **0,322135**, best28;
- gated37k: новый компактный вариант,30эпох — **0,291837**, best28;
- Optimus-style474681:30эпох — **0,338759**, best8.

Для всех: seed11, batch128, Adam .001/betas.9/.999/eps1e-8, MSE по
**train-only** standardized target, Xavier conv/linear и zero bias.
Первые3эпохи lr.001, затем cosine до.00005 на30-й; reference получает тот же
длинный recipe. Best checkpoint — validation MAE, затем RMSE, для всех участников.
Reference обучен все30эпох, не остановлен на невыгодном коротком budget.

## Что изменено в архитектуре

Старая40k:24channels, depthwise motif branch, position head1200→32.
Новая37k: stem Conv4→32/k7/GN/SiLU; две residual full-conv ветви
32→32/k5 с dilation2/4, GN/SiLU; отдельные **обучаемые по каналам** sigmoid
коэффициенты ветвей; positional head1600→16/LN/SiLU/dropout.1→1.
Gate coefficients обучаются глобально, это не input-conditioned MoE routing.
Свёрточный путь покрывает31позицию против15 у прежнего motif path; **обе**
модели и раньше используют все50позиций через readout, GN тоже связывает позиции.
Не утверждаем, что старый encoder вообще не видел остальную последовательность.

Dense head стал меньше, больше мощности перенесено в общие свёртки.
37 153 params — на **7,27% меньше**40 065; число операций при этом выросло.
Эта гипотеза проверена как один фиксированный вариант, не exhaustive NAS.

## Полученный выигрыш и границы

Long recipe против short40k: MAE ниже **31,18%** при тех же40k params.
Gated37k против long40k при тех же30эпохах: ниже **9,41%**, параметров меньше.
Gated37k против long reference: ниже **13,85%**, delta MAE **−0,046922**,
descriptive paired sequence bootstrap95 **[−0,050463; −0,043311]**.
RMSE **0,428754 vs0,490870**, Spearman **0,943313 vs0,937205**,
Pearson r² **0,937363 vs0,921229**; coefficient of determination отдельно
**0,937084 vs0,917533**.

Здесь выбирались checkpoints и compact architecture. Поэтому bootstrap после
selection — descriptive, не независимое подтверждение superiority. Один seed,
одна assay context HEK293T/eGFP/unmodified-U/rep1 и directional50nt ACGT spelling;
это не RNA folding, endogenous full-transcript или clinical validation.
Прежний провал replicate transfer и прочитанные test результаты не переписаны.
Нельзя автоматически переносить этот выигрыш на Malinois, original Optimus
checkpoint, другие лаборатории, химию или клетки.

## Исполнение, checkpoints и проверка

Код: `src/minimol/research_rna_development.py`, новая версия поверх frozen rank
helpers; старые numerical/SFT modules не менялись. Новый runtime тоже self-hash
pinned, следующие numerical изменения требуют нового модуля/версии.
Типовые операции: `rna.dev.prepare/train/verify/summarize` — всего **49**.
GPU0 только при явном device=`cuda:0` для объявленных rank/dev trainers;
остальные operations и defaults CPU. Allocator cap8%, TF32off,2CPUthreads.

Сохранены atomic complete-epoch model/current Adam/shuffle/CPU+CUDA RNG и
**best validation weights**. Current и best state различаются: resume продолжает
current optimizer trajectory, не рестартует из selected best. CPU unit test
доказывает bit-exact 7+23 resume == uninterrupted30, включая history и best weights.
Partial epoch не становится checkpoint. CUDA bit-exact не заявляется.

Reference упёрся в100секунд после23полных эпох и1150batches незавершённой24-й.
Неполные updates отброшены; обучение продолжено из durable current checkpoint
до30 в новом run, без restart/смены рецепта. Получилось **4 fresh fits /5train
processes**, а не5независимых trials. Все попытки и resume chain сохранены.
GPU update/checkpoint/validation loops и полные agent times доступны в reports;
это shared-host measurements, не гарантия скорости.

Short/long40k имеют тот же mathematical prefix. CPU prefix совпал точно;
на GPU max loss difference **2,36e−8**, max MAE difference **6,88e−8**.
`short_long_prefix_identical=false` в summary честно сохраняет отсутствие
bitwise CUDA identity, а не скрывает roundoff. Все settings и data совпадают.

Native reload проверен на всех20k validation rows каждого участника с float32
CPU/GPU tolerance1e−5; сохранённые метрики пересчитаны точно. Public inference
32rows и agent route проверены отдельно. **160tests PASS**, Ruff PASS;
один существующий Starlette/httpx warning.

CPU2threads, batch256, warmup5/repeats30, forward-only diagnostic:
long40k **1,21ms**, gated37k **1,90ms**, reference **19,39ms** median/batch.
Новая модель меньше, но forward медленнее прежней40k на этом CPU; это цена более
мощных свёрток. Diagnostic исключает encoding/load/context/I-O и не является
latency guarantee. Reference существенно тяжелее на этом host.

## Артефакты и применение

Canonical `artifacts/rna_development_v1`:
prepare/data, short40k/long40k/gated37k runs, reference30 + resumed run,
summarize/summary, native checks, timing и `status.json`.
Состав итоговой матрицы: `configs/research/rna_development_comparison_v1.json`.
Новый selected candidate `minimol-rna-gated37k-dev-v1` добавлен отдельно в
registry **v14**, **29 logical entries**, прежние defaults/карточки сохранены.
Три controls остаются доступны по своим run paths, не выданы за новые releases.
Source catalog v7/38 неизменён. Data/weights/checkpoints остаются ignored,
LOCAL_USE, publication approval отсутствует.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.research_rna_development verify \
  artifacts/rna_development_v1/gated37k_agent_run/model
```

Public prediction требует sequence и явные assay_id/cell/chemistry/reporter
из этого источника; output — ribosomes_per_mRNA, prediction, не измерение.
Пример input и receipts находятся рядом с итогом. Generic `model.predict`
поддерживает новый saved format; произвольный незнакомый assay не принимается.

Следующий этап — заранее заданное подтверждение seed29/47 для gated/reference,
затем review/annotations/overlap audit отдельной designed/human library и
freeze перед независимой оценкой. Уже просмотренные840 и rank20k не превращать
в новый tuning target. Новые validation гипотезы фиксировать отдельно;
не выдавать дополнительный подбор по этой development за независимый test.
Параллельная очередь среды: Reg adapter и research sessions, не actors/RL.
