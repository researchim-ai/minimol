# Продолжение: условная коррекция и output-only reference

Пользователь прямо попросил продолжить после результата0.38433579 на validation.
Задача этого этапа — проверить контекст базового прогноза и необходимость donor
ветки, не выдавая уменьшение macroMAE при ухудшении strong за готовую победу.

## Фиксированное сравнение

Source: pinned `configs/models/reg_prefix_research_v1.json`, текущий2,039,033prefix
с frozen base/donor и fitted measured-MAE корректором. Те же627661train и58811val,
все3измерения полные, никаких test inputs/labels. Seed11,20epochs, batch8192,
AdamW1e-4/.01, cosine, measured-MAE loss. УстановленныйLR/horizon не подбираются.

- **plain:** продолжить тот же fitted readout.2,039,033total/18,563trainable.
- **conditioned:** те же веса/init/output, плюс нулевой3→32context на прогнозах
  исходной сети.2,039,129total/18,659trainable. Точное начальное равенство plain
  проверено CPU. Парный contrast позволяет отделить context от дополнительных эпох.
- **base_only:** исходная1,884,227сеть + zero-output3→32→3корректор; всего
  1,884,454/227trainable. Эта дешёвая reference отвечает на вопрос, нужен ли donor.
  Она стартует с original base, а не с fittedprefix; это проверка полезности,
  не строго одинаковая initialization ablation по отношению к двум другим arms.

Все arms получают одинаковый порядок родителей/измерений и одинаковое число
updates, не смешивают validation с optimizer. Backbones frozen/eval; никакой KD
в текущем objective. Source prefix сам имеет strong regression, поэтому guard
reference — прежняя weakKD основная сеть, а не ухудшенный новый baseline.

## Selection и проверка

Сохраняются отдельно best **macroMAE** и best **guard-constrained MAE**, если такой
epoch существует. Guards: все3cell и weak/moderate/strong MAE<=reference×1.005,
macroRMSE<=reference×1.005. Initial snapshot учитывается; epoch0 — не новый gain.
Если ни один epoch не проходит guards, guard-candidate не изобретается.

Для каждого snapshot: полный checkpoint, отдельный reloaded full-valforward,
prediction parity max.005/mean.0005 и |MAEdelta|<=1e-5, sequence/group/target
identity, descriptive locusCI относительно priorprefix. PROMISING требует полной
горизонтной завершённости, всехguards и>=.25%MAE gain против prior0.38433579 с
negativeCI. Malinois reference0.38182421 — отдельный целевой ориентир.
Это повторно используемая development validation, не independent test/SOTA proof.

## Переиспользуемые признаки

`data/processed/reg_prefix_features_v1`: immutablefloat32features576 иbase_mu3 для
train/val, ~1.59GB, ignored/LOCAL_USE. Измеренные labels не дублируются. Manifest
связывает checkpoint/code/source-arraymanifest/sequence-order hashes и размеры;
checksums/dtypes/shapes/finite values проверяются до использования. Неполный cache
не переиспользуется и не перезаписывается. Последующие fixed-head проверки могут
переиспользовать cache вместо повторного backbone forward. Cache — производные
исследовательские данные, не материал для публикации.

## Ресурсы и lineage

Это **новый явно запрошенный пользователем этап**, cap600s GPU0only, внутри остатка
первоначального allocation после списания фактических154.951552018s последней stage.
Прежний shared1200cap со spent1026.732294605s сохранён как исторический; он не
сбрасывается, unused173s не объявляются новым24h budget. Newallocation=0.
Новый stage cap — ограничение следующего разрешённого опыта, не увеличение original
общего лимита. Оригинальный остаток до начала61256.933905731s.

Admission по реальному FP32 profile: всеfeature rows/rate×1.3+150s для трёх headfits,
reload exports/bootstrap/checks; нужны свободные diskbytes>cachebytes×1.3.
Если не помещается, NOT_ADMITTED без изменения20epoch horizons. Deadline означает
INCOMPLETE, не научный проигрыш. Признаки/sealed manifest сохраняются для будущего
reuse, но обучение коротких heads не перезапускается молча.

Code/config/tests/protocol и все parent frozen inputs закрепляются до GPU запуска.
Root `artifacts/reg_construct_context_heads_v1`; launcher
`PYTHONPATH=src .venv/bin/python scripts/run_construct_context_heads.py`.
Никаких автоматических test/publication/follow-on jobs.
