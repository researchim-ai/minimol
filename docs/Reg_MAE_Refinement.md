# Следующий шаг к выигрышу по активности: MAE refinement

20Nov2026. Пользователь просит именно обойти Malinois на общем activity benchmark.
Факт: 62582общих test-строк, наша915375params MAE0.3741538440, опубликованная
Malinois4107183params MAE0.3454403068. Требуется ещё7.674% снижения нашей MAE.
Это перспективный размер/качество, но не доказательство достижимости победы.
Тест уже просматривался: дальнейшие сравнения — public-split development/replication,
не независимое финальное подтверждение.

## Что установлено по истории обучения

Лучший validation checkpoint: epoch18, macroMAE0.4173118183.
К epoch30 train-loss упал с0.43858 до0.40270, validation0.41734; обучение
остановилось по patience12. Поэтому предложение просто увеличить60epoch horizon
не обосновано текущей кривой. Нынешний objective=L1+5assayKL+Brier, checkpoint
выбирался по MAE. Конкуренция objectives — гипотеза, а не установленная причина
разрыва. Малый LR и усреднение уменьшают колебания, но не гарантируют новые признаки.

Связанные primary sources: Malinois https://doi.org/10.1038/s41586-024-08070-z ;
LegNet https://doi.org/10.1093/bioinformatics/btad457 ; lentiMPRA LegNet
https://doi.org/10.1038/s41586-024-08430-9 . Эти работы используют собственные assay,
augmentation и objectives; их рецепты не переносить автоматически. В частности,
RC200bp вставки не эквивалентен RC600bp полной конструкции с flank. Здесь нет
слепого RC augmentation или изменения измеренных orientation targets.

## Один фиксированный рецепт

Warm-start нашего лучшего полного author checkpoint, не published Malinois.
Все627661train и58811validation, прежние фильтры/split, без дополнительного holdout,
без pseudo-labels/новых данных. Архитектура и inference915375params сохраняются.

Fine-tune6epochs максимум, patience3, AdamW lr3e-5 вместо3e-4, wd.01,batch128,
cosine6, clipping1, bf16, seed11. Loss — непосредственно rawlog2FC masked MAE,
без KL/Brier. Location head и encoder обучаются; веса scale head заморожены.
Его выход всё ещё зависит от меняющегося encoder; итоговая Brier-калибровка только
на validation. Средняя EMA весов decay.999 обновляется после каждого optimizer
step. Начальная EMA — исходный checkpoint; eval/selection всегда EMA, не выбор
между student/EMA по test. Два состояния нужны только при обучении; deployment
одна компактная сеть. Сравнение не изолирует вклад loss и EMA по отдельности.

Profile — первая эпоха того же6epoch schedule. Resume сохраняет optimizer/RNG/
loader/EMA, без повторного warm-up. Admission — measured runtime с запасом1.3,
резерв240s на проверку. Дальнейшее обучение максимум1200s.

## Граница проверки

Исходную validation MAE пересчитываем тем же evaluator/hardware. Только выигрыш
>=0.5% по полной validation разрешает экспорт candidate и повторное открытие
публичного test. Иначе NO_GO, test не читается. Это gate полезности, не обещание
что0.5%validation закроет7.67%test-gap. Никакой test-based выбор эпох/EMA decay/LR.

Если gate пройден: тот же полный public test, значения опубликованной Malinois
берутся из проверенного frozen сравнения, identities/labels/masks сравниваются
точно. Primary macroMAE, per-assay MAE, Brier, paired bootstrap по locus groups.
Меньшая point MAE означает результат этого сравнения, не universal SOTA; нужны
интервал разности, несколько seed и новый независимый holdout для релиза.

## Очередь и бюджет

`artifacts/reg_mae_refine_v1` ждёт уже запущенный `satmut_edits_v1`, сохраняя
порядок и frozen inputs предыдущих jobs. После него GPU0; GPU1 не используется.
Только фактический оставшийся R2 allowance, без reset. Profile≤300s,
fit≤1200s, comparison≤240s; нехватка времени →NO_GO. Старые runs не меняются.

Код: `reg_mae_refine.py`, `train_reg_mae_refine.py`, `admit_reg_mae_refine.py`,
`evaluate_reg_mae_refine.py`, `follow_reg_mae_refine.py`. Результат:
`artifacts/reg_mae_refine_v1/comparison.json`, либо явный NO_GO.
Не запускать очередь повторно при наличии source_snapshot/coordinator_process.

Если этот шаг не закроет разрыв, не продолжать механически те же epochs:
зафиксировать outcome, затем отдельно проверить full-train2M staged multi-scale
encoder с сохранением assay-специфичного readout и Basset feature prior. Это
следующая гипотеза, требующая отдельного runtime admission и validation сравнения,
а не уже запущенный NAS sweep. Не расширять бюджет или выбирать по знакомому test.
