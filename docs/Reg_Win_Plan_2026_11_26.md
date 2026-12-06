# План победы над Malinois: качество → воспроизводимость → компактность

26 ноября 2026. Исполнимый план следующих этапов, не уже запущенная кампания.
Точка входа: `AGENT_TASK.md`; manifest: `configs/evaluation/reg_win_campaign_v1.json`.
Прежние frozen runs и их решения не пересматриваются. Нет рецепта с гарантией
победы; есть ограниченные проверяемые гипотезы и правила смены направления.

## 1. Что именно надо победить

На общем public test62582: наш подтверждённый checkpoint **0,3611443531**,
Malinois **0,3454403068**. Нужно снизить НАШУ ошибку ещё на **4,3484%** для паритета.
На общем public validation58811: Malinois **0,3818242143**, наш лучший
НЕподтверждённый новый seed11 **0,3983068361**. Для паритета здесь нужно ещё
**4,1382%**. Последние десятые доли процента к собственному исходнику этот разрыв
не закрывают автоматически. Не переносить выигрыш с val на test.

Первичная метрика — macro MAE raw log2FC по K562/HepG2/SK-N-SH. Первый
содержательный ориентир — минимум1% лучше Malinois: validation **<=0,3780059722**,
затем frozen public test **<=0,3419859037**. Более сильная цель test<=0,3385315007
соответствует2% выигрыша. Эти пороги — цели, а не прогноз достигнутого качества.

Наши прежние mean>=0.5%gain/strong>=1%gain относительно собственной исходной
модели остаются intermediate gates, не определением победы над Malinois.
Не менять их задним числом для завершённых работ. Для новой кампании отдельно
зафиксировать сравнение MAE/cells/strata именно с опубликованным Malinois.

Источники чисел: reg_readout_evidence_v1/report.json,
reg_validation_gap_v1/report.json, reg_median_finish_v1/report.json.

## 2. Что установлено и какие объяснения пока не доказаны

- MS learning на Gosai+SHARPR+lentiMPRA улучшило val0,400565→0,399198.
  Это реальный небольшой сигнал на одном encoder, не полномасштабный эффект
  большого функционального предобучения. Gosai-only control ухудшился до0,402046.
- Адаптация обеих существующих голов дала0,398601, strong лучше1,83%, weak
  хуже1,59%. Train-only median убрала weak trade-off у seed11:0,398307.
- Seed23 с тем же encoder дал0,398939 и не прошёл mean/strong guards. Значит,
  нынешний readout-рецепт недостаточно устойчив для заявленного результата.
  Это не доказывает, что ТОЛЬКО SGD является причиной разрыва с Malinois.
- Автороподобная4,107M проверка дошла до6из64эпох, bestval0,441994.
  Это незавершённая проверка рецепта, не доказательство непригодности Basset.
- CommonContrast3,9M, компрессия Basset, attention/GRU и многие добавочные
  frozen heads не дали победы. Не повторять их под новым названием.
- Авторский optimizer/exposure отличается: active duplication, полные600bp
  RC views, batch1076/AMSGrad/restarts. Эти различия уже задокументированы;
  не выдавать их повторное обнаружение за новую гипотезу.

## 3. Этап A: один ограниченный тест устойчивости текущей1,82M модели

**Реализовать EMA только обучаемых mean-head параметров**, decay0.999, после
каждого update. Encoder и scale неизменны. Исходник обеих ветвей — один и тот же
MS target checkpoint952a4230…; существующие original+residual heads,16полныхэпох,
rawMAE, AdamW3e-4/wd.01/cosine/clip1/batch128. Median-offset заново только по train.

Сразу выполнить seed11 И23 независимо по порядку данных. Не выбирать лучший seed,
не искать decay/LR после просмотра результата, не смешивать два encoder в ансамбль.
Контроль — уже завершённые raw-head+median11/23; повторно их обучать не надо.
Сравнить обе пары, среднее и разброс; gates должен пройти КАЖДЫЙ EMA seed.

Acceptance: прежние own-baseline mean/cells/strata gates для обоих; candidate
лучше исправленного исходного контроля; actual-DNA/export parity; encoder/scale
bitwise unchanged. При успешных own-gates сохранить промежуточного кандидата.
Test только после подтверждения И достижения основного validation target из
раздела1, fixedseed11. PASS относительно исходника сам по себе недостаточен.
При NO_GO **закрыть цикл дешёвых head/offset доработок**, не крутить другие seeds.

Checkpoint: student+EMA+best+optimizer+RNG+shuffle+best-predictions; атомарно.
CPU и GPU interruption/resume tests, real-data forward parity. Не усреднять
неподвижный encoder на каждом шаге, в export только одна обычная сеть.
Предлагаемый общий cap A<=1200s из существующего остатка, admission по времени.

## 4. Этап B: понять, какую ошибку должен исправить новый encoder

Использовать frozen published Malinois predictions на той же validation и
предсказания наших11/23. Проверитьsequence IDs/labels/masks/RC/inference convention.
Построить paired error report по клеткам, weak/moderate/strong, length, GC,
source family CRE/GTEx/UKBB и доступному train-frequency/novelty proxy.
Разложение common activity/cell contrast — описательное, не аддитивное.

Сравнить MAE на фиксированном train-probe и полной val для текущих моделей и
тренируемого reference. Probe не используется для model selection и не удаляется
из train. Всегда обучаем на ВСЕХ627661Gosai train строках, как просил пользователь.
Дополнительно train-only calibration residuals, доли ошибок по диапазонам и
мощность ошибки в редких/сильных примерах. Без тест-подбора порогов/подвыборок.

Решения: большой train gap → изучать representation/optimization; малый train,
большой val gap → regularization/domain/data. Один subset или одна корреляция
не устанавливают причину. Не применять label-SE weighting как доказанный рецепт:
оно меняет оптимизируемую задачу, rawMAE остаётся основным критерием.

Артефакт `gap_report.json`: одинаковые IDs, groupwise deltas и CI, перечисление
наибольших вкладов, выбранная первичная гипотеза. Это выбирает ОДНО направление
следующего изменения, а не становится ещё одной бесконечной стадией аналитики.
Предлагаемый cap B<=600s из остатка при runtime admission.

## 5. Этап C: одна новая архитектурная семья ConstructRegV2

Основной маршрут — **полностью обучаемый construct-aware staged CNN**, а не
ещё одна голова на старых144features. Это наша инженерная гипотеза, вдохновлённая
современными compact CNN/human MPRA моделями; не заявление о новой SOTA-архитектуре.

Стартовая спецификация для реализации и проверки числа параметров:

- Реальный reporter construct600bp, с сохранением вставок короче200bp по
  авторскому adapter. Дополнительный бинарный insert-mask канал допустим как
  известная геометрия конструкта, не как новая биологическая метка.
- Motif stem kernel15–19. Затем3стадии локальных residual/inverted-bottleneck
  блоков с depthwise convolution и pointwise channel mixing; progressive pooling,
  полная рецептивная область охватывает всю вставку. Старт width128/192/256,
  два блока на стадию, expansion4, kernel7; это параметры стартовой сборки,
  не уже измеренная2M сеть. Width/readout подгоняются по СЧЁТЧИКУ параметров,
  без просмотра метрик, до целевого бюджета.
- Сохраняющий позицию readout8регионов, один общий projection и три небольшие
  частные клеточные ветви. Не считать прежний отрицательный576-bin probe тестом
  этого нового encoder. Одновременно не обещать, что positional readout поможет.
- Для первого рецепта фиксированный full-length batching и BatchNorm с проверкой
  running stats/batch1 inference. Проверки на padding, vector boundaries, gradients,
  RC semantics обязательны. Не менять нормализацию одновременно с каждым абляционным
  вариантом и потом приписывать выигрыш отдельному блоку.
- RC augmentation отражает ВЕСЬ construct вместе с insert-mask. Reverse insert
  внутри неизменного reporter — другая операция, не заменяет author fullRC.
- Никакого SVD-обрезания pretrained Basset tensors: прежний перенос сильно
  искажал признаки. Новую топологию учить на реальных labels; перенос чужих функций
  возможен отдельной абляцией, а не объявляется сохранением исходных признаков.

Всего ДВА размера одной семьи: C1 **<=2,0M**, C2 **3,5–4,0M**, каждый строго
меньше4,107183M Malinois. Точные counts/FLOPs фиксируются после реализации.
1M не стартовый обязательный потолок. Трансформер/SSM не третья автоматическая
ветка: только если B даёт проверяемую причину и меняет ожидаемый результат.

Почему этот маршрут: опубликованный Malinois использует600bp construct,
Basset-prior и клеточные branches; человеческий MPRALegNet адаптирует compact CNN
посредством pooling, receptive field и regularization. Это аргументы для проверки
компактной CNN-семьи, а не гарантия её superiority на Gosai.

## 6. Этап D: законченный training recipe, а не серия обрезанных разгонов

Один фиксированный рецепт C1/C2: весь Gosai train, основная rawMAE, truebatch128
(до начала campaign зафиксировать другой batch только по memory profile), AdamW,
head/encoder EMA0.999,1эпоха warmup и monotonic cosine до60эпох. СтартLR3e-4,
wd0.01, clip1; это проверяемая стартовая гипотеза, не найденный оптимум.
Физическая RC view случайно выбирается для каждого конструкта, без обязательного
удвоения epoch; счётчики unique rows / presentations / updates обязательны.
Оценка fullRCmean для C и Malinois, стоимость обоих forward входит в latency.

Ранняя остановка по неизменяемому правилу: не ранее16эпох, patience12validation
проверок без улучшения, максимум60эпох. Step0baseline сохраняется. Profile1–2эпох
служит ТОЛЬКО измерению скорости/памяти; продолжать ТОТ ЖЕ optimizer/schedule,
не новый warmup. Нельзя объявить медленно обучающийся вариант проигравшим по2эпохам.
Последний checkpoint не заменяет best. Сравнивать raw и EMA при диагностике,
но выбор export заранее задан EMA validationMAE.

Если оба C-варианта проигрывают и B не объясняет причину, один диагностический
reference: продолжить сохранённый автороподобный4,107M checkpoint по ИСХОДНОМУ
64epoch schedule до зафиксированного завершения/early-stop, без новых6epoch rungs
и без сброса AMSGrad/restart state. Исторические pretraining/private rows остаются
неизвестными: это public-data reproduction, не bit-identical original training.
Reference нужен только чтобы различить неработающий trainer и слабую C-семью;
его не переобучать ради очередной таблицы. Результат не обязан повторить released
Malinois, и это не означает автоматически ошибочность опубликованных метрик.

Выбор победителя C1/C2 по frozen val policy. Потом **два дополнительных полных
encoder seed23/47**, а не только readout shuffles. Самый удачный seed не продаётся
как устойчивый результат. Для сильного заявления нужны три согласованных run,
per-seed mean/strata/cells и uncertainty across seeds отдельно от locus bootstrap.

## 7. Этап E: дополнительные данные по результату, а не «долить всё»

Не повторять уже завершённый SHARPR/lenti late-transfer под новым именем.
Если B/C указывают на нехватку representations/generalization, следующий corpus
audit — SuRE/PARM. Учесть, что исходные K562/HepG2 PARM fragments происходят из
SuRE: это не два независимых корпуса. Сохранить variable-length, train-only counts
normalization, chromosome/exact/RC/overlap-parent purge до pretraining.

Отдельные assay/cell heads и source-balanced sampling; не смешивать их raw targets
с Gosai. Gosai rawMAE/существующая target-голова остаются anchor при переносе, чтобы
не повторять существенный post-pretraining drift. Ровно один preregistered transfer
recipe плюс его Gosai-only update-matched control; потом одинаковый Gosai target.
Гиперпараметры и cap фиксируются ДО labels новой validation, не по headline counts.

Сначала source manifest, data-specific rights, число независимых новых construct/
locus groups, реальный novelty относительно всех Gosai splits. Подготовленную
lenti subset не выдавать за весь Agarwal corpus. Синтетические DNA без измерений
не добавляют новых экспериментальных labels. Teacher predictions помечать отдельно.
Публикация данных/весов не входит в этот план исполнения автоматически.

## 8. Этап F: как получить1–2M победителя, если сильнее только C2

Если C1 сам победил — distillation не обязательна. Если выиграл только C2,
зафиксировать собственный teacher, обученный только на разрешённом train, и
обучить1M/2M student на measured Gosai + teacher targets с разделёнными loss.
Мутации/RC/пертурбации разрешены как unlabeled input для teacher, не как новые
экспериментальные измерения. Сохранить measured-label anchor и update-matched
student без distillation. Model-generated val/test labels не используются дляfit.

Победа student проверяется на настоящих метках. Он не обязан превзойти teacher;
цель — сохранить выигрыш teacher над Malinois при меньшем размере/стоимости.
Ensemble допустим как training-only teacher, в финальном compact inference одна
сеть. Считать полные params и RC cost, не называть два1,8M encoder одной1,8M моделью.

## 9. Бенчмарк, релиз и бюджет

Публичный train/val/test:627661/58811/62582, QC/IDs/assay order неизменны.
Авторский README содержит примеры с иными val/test chromosomes: не копировать
их вместо нашего проверенного split manifest. Official test уже многократно
просматривался: это replication comparison. Новую независимую release-панель
резервировать из НЕдобавленного корпуса/измеренных synthetic families ДО обучения,
с family/locus grouping и проверкой совместимости assay. Нельзя обещать независимый
test после отбора на этих же публичных данных.

После fixed candidate и трёх encoder seeds: единственный заранее выбранный seed11
для основного paired test сравнения, остальные seeds — для заранее объявленной
оценки разброса без нового выбора модели. Возможность оценить все test seeds
должна быть объявлена до test, не при неудаче seed11. Никакого test-based ensemble.
Победа: test target из1, отрицательный paired locusCI для разности с Malinois,
ни одна клетка не хужеMalinois более чем на1%, ни одна из weak/moderate/strong
групп не хуже более чем на0,5%, без скрытого увеличения input/view/ensemble cost. CI после
development search описательный; внешняя панель нужна для сильного release claim.
Brier/калибровка/ранжирование — отдельные secondary metrics, а не замена проиграннойMAE.

Размеры партии1/128, latency/p95, peakVRAM, disk size, complete preprocessing+RC
runtime; версии данных/кода/весов, model card и ограничения. Carbon и MPRALegNet
расширяют benchmark после основного результата: одинаковые данные/heads/outputs,
не сравнивать zero-shot text response с обученным regression checkpoint.

Текущий ledger parent `reg_median_finish_v1`: **4757,89353s остаётся**. Новая
аллокация **0**. A+B допускаются только по профилю в этом остатке.
Для основной C–F кампании предлагаемый отдельный потолок **24 GPU-часа наGPU0**,
**НЕ выделен и НЕ запущен**. Это верхняя граница для admission, не обещание, что
все условные ветви поместятся. До старта получить секунды/эпоху и зарезервировать
полные C1/C2, два независимых winner seeds, evaluation и все conditional jobs.
Если сумма с30%запасом не помещается, сократить число вариантов/отложить E/F,
не урезать завершённый training protocol до6эпох и не сбрасывать потраченный бюджет.

Deliverables: immutable campaign manifest, profiles/admission, resume checkpoints,
per-seed reports, paired predictions, exportedsinglemodel, final success/NO_GO.
План не подразумевает новых тренировок до запуска соответствующего bounded stage.

## Проверенные первичные источники

- [Gosai2024, Nature, Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11525185/):
  Basset backbone, reporter600bp, full-constructRC, pretraining и training search.
- [Авторский CODA/BODA2](https://github.com/sjgosai/boda2): model/weights/modelcode
  MIT, остальные компоненты AGPL; data rights проверяются отдельно.
- [Agarwal2025, Nature](https://pmc.ncbi.nlm.nih.gov/articles/PMC11903340/):
  human MPRA/LegNet adaptation и источник имеющихся lenti данных.
- [human_legnet](https://github.com/autosome-ru/human_legnet): human MPRA implementation.
- [LegNet paper](https://doi.org/10.1093/bioinformatics/btad457):
  результаты другой MPRA-задачи мотивируют эксперимент, не доказывают Gosai superiority.
