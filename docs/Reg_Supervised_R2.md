# R2: supervised1M, источник данных и режим обучения

2026-11-18. Реализовано и поставлено в bounded очередь. Учитель не используется.

Последнее исполнение: `artifacts/compact_reg_r2_supervised_gpu0_v3`. GPU0v2 profiles
при concurrent2M:fit440.70s/414.43sза2epochs; прогноз60epochs превышает неизменный
10800s job cap. Ни одного long run там не началось. После завершения2M запущен
повторный профиль на свободнойGPU0. Старые данные сохранены,935.1454sвычтены;
остаток39491.7331s. Архитектурная очередь теперь `compact_reg_r2_architecture_gpu0_v4`.

Актуализация по указанию пользователя: R2 перенесён наGPU0, активный stage
`artifacts/compact_reg_r2_supervised_gpu0_v2`. Первый профиль запущен параллельно
текущему2Mseed47. Старый GPU1 wait остановлен до начала profiles/train, история
сохранена; prior elapsed2773.1215s вычтен из43200s. Новый stage cap40426.8785s.
Дальнейшая архитектура следует наGPU0 через `compact_reg_r2_architecture_gpu0_v3`
и получает только фактический остаток. Старые GPU1 процессы не перезапускать.

## Проверка источника

Исправленная авторская TableS2 от2024-02-16, GCS generation1708061485108092,
sha256f73e8397358a2563098b07cef401b85246e2b84468e573309265198d63b4e834,
совпадает с нашим processed original-train cache:

- Все668946sequence hashes найдены в авторской таблице на train-хромосомах.
- Все1943790observed assay cells совпали при atol/rtol1e-6; maxdifference4.77e-7.
- Validity masks совпали полностью. Сам train534372, остальные inner-dev/cal.
- Evaluation/test targets не разбирались: строки7/13/19/21/X пропускались до
  преобразования activity/error fields в числа.

Audit: `artifacts/compact_reg_r2_audit_v1/audit.json`, source metadata рядом.
Это source parity с исправленной публичной TableS2, не полная реконструкция
исторического авторского MPRA_ALL_v3 и не происхождение parent_weights.
Большой другой pretraining corpus Malinois этим не установлен.

Таблица хранится только в ignored artifacts, LOCAL_USE; dataset не расширен.

## Что проверяем

Два fresh seed11 runs с одинаковыми1088963parameters и той же loss:

- positional_1m:canonical training, up to60epochs/patience12.
- positional_1m_rc:random insert RC с вероятностью0.5 на train, тот же бюджет.

AdamW3e-4/weight_decay.01,cosine60epoch schedule,bf16,batch128,grouped loader,
Huber+hard-event Brier; calibration только исходный inner-cal. Никаких pseudo labels,
teacher weights в student и дополнительных источников. Long60 отличается от
старого20 не только шагами, но и полной cosine trajectory; это сравнение режимов.

RC переворачивает только valid sequence prefix и сохраняет N/right padding.
Inference остаётся canonical: усреднение distribution heads по RC здесь не
вводится. Assay label mapping и mask не меняются. Старые source/receipts сохранены:
новые `reg_supervised_r2.py`, `reg_supervised_engine.py`, `train_reg_supervised.py`.

## Исполнение и бюджет

`artifacts/compact_reg_r2_supervised_v1/execution_plan.json`, stage наGPU1.
Сначала bounded wait≤7200s: specialist benchmark должен завершиться или явно
упасть, а GPU1 должна занимать<1GiB. Чужие процессы не останавливаются.
Затем2epoch profiles обоих recipes. Gate≤600s/peak<20GiB, verified receipts,
source parity PASS. Admission прогнозирует оба60epoch jobs по measured fit time
с20%запасом и300sна report; каждый projected job должен помещаться в10800s.
При провале gate длинные jobs не начинаются.

Общий R2 cap43200s на одной GPU, включая wait/profiles/retries/evaluation —
консервативная реализация предложенных12GPUh. Старые бюджеты не сбрасываются.
Это начальная диагностическая серия R2; дополнительные seeds/архитектуры должны
учесть её фактические затраты в том же12h allowance, а не получить новый лимит.

Автоматический итог `comparison.json`: paired inner-development Brier vs прежний
1M20epoch seed11, per-assay MAE/correlations, epochs_ran, adjusted descriptive
group CI двухcomparisons. Это один seed и уже используемый development; independent
superiority/публичный release из него не следует. Official test не открывается,
19/21/X не используется для выбора между этой парой.

## Следующие решения

Если long или RC даёт устойчивый dev выигрыш без per-assay MAE провала, подтвердить
новыми seeds с учётом оставшегося R2 budget. Если выигрыш отсутствует, сохранить
negative result и перейти к readout ablation/диагностике objective, а не объявлять
недостаток данных или необходимость KD доказанными.

Расширение реальными study — отдельная data curation/multitask ветка: проверить
assay scale, experimental context, overlap, права и зарезервировать внешний study
для оценки до смешивания данных. KD остаётся optional comparison.

Проверки: source parity integration с held-out sentinel, RC involution/padding,
точное совпадение исходных weights/canonical outputs, bit-exact CPU resume с
augmentation RNG, admission total/per-job caps. До измерений новых runs качество
улучшенным не считается.
