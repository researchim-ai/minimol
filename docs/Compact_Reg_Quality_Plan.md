# Компактный Reg: план выхода на сильный специализированный результат

Статус: исполнимый план следующего этапа, не отчёт о достигнутом качестве.
Дата:2026-11-18. Новые серии этого плана ещё не запускались.

Уточнение приоритета после проверки training exposure: дистилляция не обязательна
и пока не основной путь. Сначала установить exact dataset/filter/training recipe
parity с Malinois; затем сравнить supervised обучение компактной архитектуры с
начала и data expansion/multitask pretraining. KD ниже — отдельная optional ветка,
а не предпосылка успешной модели. Предложенный12h план до этого аудита пересобрать,
не запускать автоматически исходную2×2 серию как единственный маршрут.

Наш train534372objects, inner-dev67589, inner-cal66985 из того же study. Точный
row-level состав авторского MPRA_ALL_v3 не сопоставлен с нашим processed cache.
В model graph_hparams есть parent_weights: факт warm-start подтверждён, происхождение
parent training data не установлено. Не объяснять gap «большим pretraining corpus»
без проверки. Оригинальный checkpoint epoch97 против наших до20epochs, batch1076
против128 и другой optimizer/scheduler: architecture superiority из этого не следует.

## Цель продукта и критерий успеха

Один вход: ДНК insert до200bp. Выходы: активность K562/HepG2/SK-N-SH,
вероятность превышения заданного log2FC порога, ранжирование кандидатов.
Первый релиз — специализированный sequence-to-activity predictor. Decision/LLM
ветка не входит в этот quality sprint.

Основной размер:0.7–1.2M измеренных parameters, без внешнего teacher при inference.
Дополнительный ultra-small≤0.5M — только после успешного основного студента.
2M остаётся исследовательским comparator: ширина сама по себе не закрыла gap.

Предусмотрены два честных уровня успеха:

1. Compact parity:≤1.2Mparams, macroMAE и Brier не хуже сильного comparator более
   чем на2%relative; предварительно фиксированные non-inferiority margins.
   Подтверждение требует верхней границы paired CI relative degradation≤2%,
   а не только похожих средних. Нужна также измеренная экономия размера/памяти.
2. Compact superiority:≤1.2Mparams,≥2%relative Brier improvement с верхней paired
   CI delta<0, без ухудшения macroMAE более1% и без существенного провала отдельной
   assay. Порог per-assay deterioration заранее зафиксировать как≤3%relative MAE.
   Это амбициозная цель, не обещание и не причина скрывать parity/NO_GO.

Окончательные gates фиксируются до нового независимого evaluation. Margins и
метрики не менять после просмотра его labels. Размер сам по себе не доказывает
меньшую latency: измерить отдельно.

## Точка старта

Прямой author-validation benchmark512cal/4096eval на19/21/X:

- Malinois4.107M: macroMAE0.367347, common-calibration Brier0.076615.
- Minimol1.089M: macroMAE0.426122, Brier0.087534.
- Minimol1.978M: macroMAE0.425974, Brier0.087746.

Gap значителен. Нельзя рекламировать «та же точность» на основании текущих данных.
Carbon pilot — дополнительный practical comparison, не главный quality gate.
Published Malinois имеет другой training budget и transfer pretraining.
Числа выше — ориентир на данном split; не переносить эти абсолютные пороги на
новый dataset как обещанную точность.

Текущие процессы завершить и сохранить:2M seeds23/47 наGPU0 и HumanLegNet
profile/admission/full seed11 наGPU1. HumanLegNet profile уже PASS106.70s,
прогноз full run с запасом1165.14s. Не запускать их дубликаты и не менять frozen
source. Эти результаты могут уточнить выбор comparator до нового protocol.

## Шаг0: установить корректную мишень

1. Собрать текущие3seed2M и HumanLegNet reports; сравнить per-assay MAE,
   correlations, Brier, bias по диапазонам активности и длинам.
2. Проверить совместимость labels: dataset activity scale, assay order, author
   plasmid flanks, strand averaging. Malinois strictly loaded из авторского
   checkpoint; его forward/input protocol уже закреплён.
3. Повторить небольшую численную проверку teacher adapter на batch1/128 и RC,
   зафиксировать dtype,TF32/backend и tensor tolerances до измерений. Не выбирать
   выгодную strand convention по evaluation score.
4. Назначить Malinois обязательным comparator. Если свежий HumanLegNet сильнее,
   добавить его до независимой оценки; не удалять неудобного конкурента.

Артефакт: `artifacts/compact_reg_r2_v1/baseline_audit.json` с source/model/input
hashes, per-assay diagnostics и frozen comparator list.

## Шаг1: использовать Malinois как учителя

Teacher — published4.107M Malinois, frozen. Для каждого inner-train object
вычислить3location targets с теми же flanks/strand conventions. Кэшировать только
targets+sequence_hash+provenance в ignored artifacts; teacher inference нужен один
раз. Не использовать official test или evaluation labels для targets/выбора loss.

Teacher обучался на более широком train. Такой student — transfer/distillation
track. Не выдавать его за результат архитектуры, обученной только с нуля, и не
считать teacher train predictions независимыми измерениями качества.

Первый KD loss:

`L = Huber(student_mu, observed_y) + hard_event_Brier + 0.5*Huber(student_mu, teacher_mu)`.

Hard labels остаются обязательными; их mask сохраняется. Teacher imitation на
неразмеченных assay cells — отдельная последующая ablation, не скрытая смена
coverage. В первом screen KD location term использовать на тех же observed cells.
Все части усреднять по одинаковым валидным cells; коэффициент0.5 фиксирован
заранее. Это отделяет пользу teacher targets от увеличения supervised coverage.

Сначала только KD location: teacher не имеет learned calibrated scale head.
Не превращать его regression output в «истинную вероятность». Soft event targets
с фиксированной temperature — возможный следующий эксперимент при доказанной
пользе location KD; такой sigmoid нужно называть soft target, не confidence.

Scale head студента продолжает учиться по истинным event labels. Calibration fit
только на внутреннем calibration split, checkpoint selection только inner-dev.

Артефакт: teacher cache manifest, exact hashes, coverage/missingness, throughput,
weights identity и отсутствие evaluation/test targets в cache.

## Шаг2: четыре эксперимента вместо бесконечного поиска

Первый screen — fresh seed11, все20epochs/patience5 и одинаковые данные,
optimizer/scheduler/batch/thresholds. До запуска зафиксировать одну новую
архитектуру и точный param count; не подбирать ширину по benchmark labels.

- A0: нынешний positional1M, hard labels — fresh anchor.
- A1: та же архитектура +location KD.
- A2: новый compact positional readout, hard labels.
- A3: тот же новый readout +location KD.

Это2×2 ablation: можно отделить пользу архитектуры от teacher. Не сравнивать
единственный удачный новый seed только с худшим историческим seed.

Новая архитектура первой итерации:

- Сохранить рабочий convolution encoder и6blocks; не менять всё одновременно.
- Сравнить его текущий4bin readout с8bin readout, сохраняющим позиционные
  признаки до assay-specific location/scale heads, вместо раннего схлопывания
  всех bin features в один общий вектор.
- Ограничить width/low-rank projections так, чтобы полный count≤1.2M. Проверить
  способность изменять assay-specific position weights и отсутствие padding leaks.
- Не добавлять Transformer/случайные крупные модули без результата этой ablation.
  Ранее маленькая depthwise модель проиграла; её не считать готовой заменой encoder.

Обязательные проверки: finite masked losses, true sequence lengths, N handling,
RC conventions, deterministic CPU resume с optimizer/scheduler/RNG, cache alignment.
Новые engine/model версии; historical source files не переписывать.

Выбор top configuration только по inner-dev Brier с guardrail macroMAE/per-assay.
Две лучшие configurations продолжить на seeds23/47 при наличии бюджета. Если
выигрыш неустойчив или precision gate провален — сохранить NO_GO и диагностировать
teacher bias/underfitting; не открывать новый evaluation ради выбора winner.

## Шаг3: ранжирование как практическая проверка

Для фиксированных K562/HepG2/SK-N-SH задач сравнить на одинаковых pools:
top1/5/10% hit precision при заранее заданных thresholds, mean selected activity,
cell-type selectivity (target−max off-target), regret относительно observed best.
Разрешать только заранее зафиксированный feasible pool; не выбирать удачный
threshold/клеточную линию после оценки. Интервалы считать по locus groups.

Это retrospective enrichment по измеренным MPRA labels. Без новых wet-lab
измерений не называть его экспериментальной валидацией сгенерированных sequences.
Генерацию DNA не добавлять в первый релиз, пока предиктор не закрывает quality gap.

## Шаг4: честная итоговая проверка

Старый test7/13 уже открыт;19/21/X уже используется в сравнении. Оба набора
сохранять как historical/development evidence, не превращать в новый sealed test.

До итоговой кампании найти новый внешний MPRA study/ещё не использованную
совместимую evaluation часть и проверить права, activity definition, длины,
assay compatibility, sequence/RC/locus overlaps и возможное teacher exposure.
Если нет всех3assays — отдельно заявлять поддержанные assays, не объединять
несовместимые scales. Если свежего holdout нет, можно выпустить research preview
с этим ограничением, но не заявлять independent superiority.

Заморозить один student family, calibration maps, comparator settings, paired
metrics и права до доступа к новым labels.3seeds отдельно от single/ensemble
claims. Не вводить ensemble post-hoc и не называть сумму parameters одной моделью.

Основные outputs: raw MAE/Pearson/Spearman, object-macro Brier, top-k utility,
per-assay breakdown, grouped paired CI и3seed consistency. Confidence interval
по loci не заменяет uncertainty между seeds; оба источника показывать явно.

## Шаг5: размер, скорость и выпуск

Сначала доказать качество FP32/BF16. Затем измерить каждый режим на одинаковом
hardware и inserts:CPU1/8threads,GPU batch1/128,30warmups,100timed repetitions,
CUDA synchronize, p50/p95, sequences/sec,peak memory,package bytes.
Размер≤1.2M против4.107M даёт компактность по parameters; ускорение измерить,
не выводить из отношения sizes. INT8/quantization — отдельная derivative с
численной и quality проверкой; исходные calibration maps молча не переносить.

Research package: safetensors, input validation, batch/rank API, model card,
reproducible benchmark scripts, hashes, limitations и exact selected seed policy.
Никаких raw datasets/teacher weights/optimizer state в публичном package.
Текущий Malinois dataset имеет LOCAL_USE/no-redistribution status в реестре:
публикация наших новых весов требует отдельно подтверждённых прав. MIT license
teacher code сама по себе этого не разрешает. Публикация не запускается этим планом.

## Конечный вычислительный бюджет и порядок

Новая R2 серия — отдельный предложенный cap12GPUh, включая teacher cache, profiles,
четыре seed11 runs, до четырёх дополнительных seed runs и финальную локальную
оценку. До её запуска записать exact frozen plan и reservation; этот документ
сам по себе не запускает jobs. Исторические R1/Carbon/specialist budgets не сбрасывать.

Сначала10kobject teacher profile и2epoch profiles обеих student architectures.
Прогнозировать всю выбранную серию по измеренным fit/startup/eval временам с20%
запасом. При peak≥20GiB или выходе за остаток cap — NO_GO/меньшая серия, не
автоматическое увеличение времени. Учёт cumulative across retries/restarts.
2GPU можно использовать для независимых runs; считать сумму GPU-time, не walltime.

Порядок исполнения: завершить активные сравнения → baseline audit → frozen R2
protocol/budget → teacher cache → profiles/admission → A0–A3 → дополнительные
seeds → выбрать одну family → новый независимый benchmark → package/release review.

Главная развилка: сначала попытаться получить1M student с качеством Malinois;
после parity добиваться≥2% преимущества, а затем уменьшать до≤0.5M. Не подменять
эту последовательность релизом очередной более широкой модели.
