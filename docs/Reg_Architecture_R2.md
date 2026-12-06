# R2: архитектурная ablation assay-specific positional readout

2026-11-18. Реализована и поставлена в последовательную очередь; quality gain
пока не измерен. Размер1057570parameters против1088963у исходного1M.

Активная очередь после переноса пользователем наGPU0:
`artifacts/compact_reg_r2_architecture_gpu0_v3/status.json`. Parent теперь
`artifacts/compact_reg_r2_supervised_gpu0_v2`, его cap40426.8785s уже исключает
2773.1215s прошлого ожидания. Старый GPU1 follower отменён до обучения. Не
дублировать очередь и не выделять новый12h allowance.

## Гипотеза

Текущий4bin readout объединяет positional features в общий representation до
assay heads. Новый readout сохраняет8bin features до выходных голов и обучает
отдельные query vectors для K562/HepG2/SK-N-SH. Это проверяемая гипотеза о пользе
cell-type-specific position weighting, не установленная причина текущего gap.

Encoder остаётся160channels/6blocks,тот же stem/dropout/dilations. Его initial
weights при одном seed точно совпадают с исходным1M. Старый unused global pool
удалён из нового encoder, лишних trainable parameters нет.

Vectorized pool: hidden[B,C,L]→masked per-assay/per-bin attention→[B,A,8,C].
Bin positions зависят от valid sequence length; padding не участвует в softmax.
Пустые bins дают нулевые features. Shared projection8C→96,assay embedding,
GELU/LayerNorm и location/scale output. Scale positive:0.05+softplus(raw).

Random insert RC на train, canonical inference. Предыдущий supervisedR2 RC
control имеет тот же60epoch/patience12 budget,AdamW3e-4/cosine,bf16/batch128 и
Huber+event Brier loss. Данных/teacher targets не добавляется. Таким образом,
новый readout сравнивается прежде всего с RC control при одинаковом режиме.
Параметры немного различаются; выигрыша по качеству это заранее не обеспечивает.

## Очередь и бюджет

`scripts/follow_reg_architecture.py` запущен. Запись процесса:
`artifacts/compact_reg_r2_supervised_v1/architecture_followup_process.json`.
Состояние: `artifacts/compact_reg_r2_architecture_v1/status.json`.
Source hashes фиксируются при постановке, до ожидания parent; drift запрещён.

После полного supervisedR2 отчёта проверяются receipts. Новый stage cap равен
исходным43200s минус фактический parent elapsed. Никаких дополнительных12h.
Если осталось<1800s — NO_GO без профиля. Иначе2epoch profile; gate≤600s/peak<20GiB,
parameters≤1.2M,прогноз60epochs×1.2≤10800s и помещается в остаток с300sдля report.
Только после PASS fresh seed11 full training. Resume/повторные попытки расходуют
тот же лимит. Не запускать дубликат рядом с текущим parent.

Report `comparison.json`: paired inner-development Brier против canonical и RC
60epoch controls, descriptive adjusted97.5%group CI, per-assay MAE/correlations,
epochs_ran и measured count. Это один seed, не independent superiority.
Новый official/chromosome test не открывается. Дополнительные seeds требуют
учёта всех parent+child затрат в том же R2 cap.

## Следующие гипотезы, ещё не реализованные как эксперименты

1. Нормализация: наш encoder использует per-example GroupNorm, авторский Malinois
   — BatchNorm. Возможно, normalization влияет на информацию об абсолютной
   активности; это гипотеза, не найденный баг. Нужна отдельная mask-aware ablation,
   поддерживающая batch1 inference и корректные running statistics.
2. Loss alignment: Malinois оптимизирует L1+KL между assay outputs; у нас Huber+
   event Brier. Научиться лучше ранжировать cell-type specificity можно отдельной
   ablation objective, сохранив honest calibration и missing-label masks. Не
   применять KL через отсутствующие assay labels и не менять сразу architecture.
3. Данные: multitask training на совместимых study с раздельными assay/context
   heads после проверки шкал/прав/overlap; внешний evaluation reserve до обучения.

Приоритет после текущих runs определяется результатами: long/RC effect → readout
effect → одна обоснованная normalization/loss ablation. Не расходовать бюджет на
случайные Transformer/depthwise/width sweep без проверяемого вопроса.

## Проверки реализации

4новых unit tests: encoder initialization/count; assay-specific pooling/emptybins;
nonzero-head padding invariance и finite gradients всех trainable parameters;
bit-exact CPU resumed training с augmentation RNG. Семь целевых tests вместе с
supervisedR2 passed. Исторические297tests прошли до добавления этой архитектуры.
Полный benchmark качества ещё не выполнен; улучшение не заявлено.
