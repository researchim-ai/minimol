# Следующий опыт: поправка для активных последовательностей (24Nov2026)

Статус: обновлённая диагностика и исполняемый протокол будущего опыта.
В этом разборе новое обучение НЕ запускалось. Сохранять лучший checkpoint
`artifacts/reg_readout_probe_v1/summary/candidate.pt`,1819506params,
testMAE0.3611443531. Malinois0.3454403068, нужно ещё4.35%снижения нашей ошибки.
Эта величина не означает достижимости или близости к гарантированной победе.

## Что изменилось после обновления лучшей модели

Аудит:`artifacts/reg_next_strategy_v2/current_validation_gap.json`.
Aligned58811validation; только ранее сохранённые predictions, без нового test.
Перед анализом проверены receipts завершённого selective finish.

По max измеренной активности среди3клеток:
- weak<0.5:27226строк, нашаMAE0.2475407 противMalinois0.2596728;
- moderate[0.5,2):21192строк,0.3802069 против0.3474470;
- strong>=2:10393строки,0.8429480 против0.7719151.

Итог0.4005653 против0.3818242 на validation. Положительные вклады в разрыв:
moderate0.0118047,strong0.0125528; weak компенсирует0.0056164. Поэтому старое
утверждение «77% разрыва — moderate» больше НЕ описывает текущую лучшую модель.
Оно относилось к предыдущему encoder без улучшенной residual-головы.

Новая голова улучшила weak иmoderate, но strongMAE выросла с0.8078385 до0.8429480.
Это реальный trade-off на validation, не противоречащий общему улучшению test.
Нельзя считать MAE на всех клетках доказательством улучшения каждого activity-среза.
Срез по истинному y — диагностический; шум и регрессия к среднему влияют на него.
Он не доказывает архитектурную причину и недоступен модели во время inference.

Дополнительная grouped OOF affine calibration нашей новой модели:
0.4005653→0.4005031 (~0.016%). У Malinois та же процедура0.3818242→0.3776990.
Простая поправка масштаба/сдвига больше не выглядит существенным нашим резервом.
Selective tail refinement: лишь0.0299%validationgain сCI через0. Это конкретный
отрицательный рецепт, не доказательство невозможности улучшать encoder вообще.

## Первый приоритет: learned activity gate + небольшой correction expert

Гипотеза: conditional correction позволит улучшить active subset, не перенося
тот же сдвиг на уже хорошо предсказываемые слабые последовательности.
Это НЕ гарантируется срезом по истинному y и требует matched проверки.

Frozen source включает ВЕСЬ текущий лучший encoder и прежнюю residual-голову.
Доступные признаки:144итоговых encoderfeatures+3текущих предсказания=147чисел.
Стандартизация новых147features только по train, без изменения исходного пути.

A, plain correction:147→128→3,19331новый параметр.
B, gated correction: expert147→96→3 (14499params) плюс
activity gate147→32→3 (4835params), итого19334новых параметра.
Общий deploy1819506+19334=1838840params, менее2M. Никакого нового Transformer
и дополнительного encoder. A/B отличаются практически одинаковым числом параметров.

Выход B по каждой клетке:
`mu = mu_source + sigmoid(gate(features)) * expert(features)`.
Gate обучается предсказывать вероятность observed activity>=2 по train labels;
при inference получает ТОЛЬКО DNA features/current predictions, НЕ истинный y.
Не маршрутизировать validation/test по фактической активности.
Последняя карта expert нулевая; gate bias — train-only logit class prior,
последние gate weights нулевые. Начальные raw predictions строго сохраняются.

Первый фиксированный рецепт:
- A: rawMAE. B: rawMAE +0.05*BCE gate против train-only activity>=2 по3клеткам.
  Это изменение архитектуры И вспомогательного loss, а не чистая ablation gating.
- Uniform train, без active oversampling и teacher targets в этом опыте.
- FP32 frozen features вGPU RAM, trainfeatures на диск не писать.
- AdamW3e-4/wd.01,16epochs,cosineдо0,batch128,clip1,seed11; безEMA.
  Одинаковая последовательность primary training IDs и validation cadence.
- Existing source целиком frozen/eval; никаких updates последних блоков.
- Validation каждую эпоху, source/step0 может остаться лучшим.

Проверки до запуска: нулевая поправка сохраняет реальные predictions; frozen
weights неизменны; grad идёт только в новые головы; inference не принимает labels;
train-only statistics; padding и реальный DNA export совпадают с cached inference.
Размер/latency измерить, gate classification scores считать диагностикой.

Отбор ДО test:
- meanrawMAE минимум0.5% лучше source И matched plain correction;
- ни одна клетка не хуже source больше1%; weak-срез не хуже source больше0.5%;
- strong-срез минимум2%лучшеsource; moderate не хужеsource больше0.5%;
- descriptive groupCI deltaMAE upper<0, но reusedvalidation не независимое доказательство.
Если plain correction сам квалифицируется по source иactivity guards, сохранить
его как отдельный простой результат, не объявляя gate полезным.
Не выбирать по activity subgroup вместо ухудшившейся общей MAE.

Затем подтверждение нового readout seed23, fixedsourceencoder, те же правила.
Только заранее зафиксированный seed11winner после подтверждения — один known-public
test. Никакого testseed23, подборов порогов/посткалибровки поtest. Публичный test
уже изучался проектом; внешний holdout остаётся необходим для сильного релиза.

Compute: наследовать фактический остаток selectivefinish2380.04847s;
новый budget0. Предлагаемый общий cap800s (profile/extraction180,A/B240,
confirmation180,conditionalcomparison120,overhead80). Сначала профиль;
если полный протокол не помещается, до fit зафиксировать меньший равный horizon
или отказаться от запуска, не начинать бесконечный sweep. После запуска протокол
и источники должны стать immutable. Пока эти800s НЕ потрачены/не зарезервированы
отдельным запущенным StagePlan; нельзя считать их уже выполненным экспериментом.

## Если gate не помогает

Следующий ограниченный диагностический шаг — multi-layer frozen feature readout,
а не очередное unfreeze. Проверить pooled features раннего/среднего/последнего
encoder blocks с сопоставимым по параметрам head. Финальные576bins уже не дали
выигрыша; intermediate layers — ДРУГАЯ гипотеза, не повтор того же опыта.
При отрицательном probe прекратить наращивание readout на этих features.

Отдельный более сильный рецепт — task-matched distillation от опубликованного
Malinois на нашихTRAIN sequences: измеренные labels остаются основной целью,
teacher predictions — явно отдельная вспомогательная цель, не новая biologicaltruth.
Teacher не нужен при inference. Отдельно контролировать обычный rawMAE fine-tune
и учитывать teacher pretraining/лицензию; нельзя объявлять одинаковое pretraining
с чистым supervised baseline или обещать обогнать teacher. Это перенос известной
компрессии знаний, а не новый независимый экспериментальный датасет.

## Исследовательская опора и границы переноса

- [Jacobs et al., Adaptive Mixtures of Local Experts](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf),
  NeuralComputation1991: общая идея learned routing/специализации. Их результат
  на другом типе задач не доказывает улучшение Gosai; наш вариант — адаптация.
- [Datta et al., Frozen but Not Always Accessible](https://arxiv.org/abs/2608.05329),
  препринт2026: анализ genomic models показывает, что final pooled features
  могут не делать всю биологическую информацию доступной downstream probe.
  Это мотивация intermediate-feature диагностики, не доказательство для ExpandedReg.
- [Hinton et al., Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531),
  2015: компрессия предсказательной информации в deploy-модель меньшего размера;
  не прямой MPRA benchmark и не гарантия regression MAE gain.
- [LegNet](https://academic.oup.com/bioinformatics/article/39/8/btad457/7230784),2023:
  успешная soft classification отражала физические GPRA sorting bins. Gosai
  continuous log2FC не имеет тех же18bins: механически копировать ordinal loss
  без самостоятельной проверки не следует.

Ни один из путей не является «100% рецептом». Критерий прогресса — заранее
зафиксированный gain и отсутствие провала на полезных active sequences,
а не успешный запуск ещё одного обучения.
