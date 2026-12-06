# Продолжение: небольшое улучшение при меньшем размере, без смены reference

Получен отдельный исследовательский кандидат **2 051 556params /MAE0,377478284 /
RMSE0,576927406** на прежних58811validation DNA. Frozen reference437872df… имеет
2 053 557params /MAE0,378018638 /RMSE0,578306584. Кандидат на2001параметр меньше,
MAE лучше на **0,1429%**, RMSE лучше на **0,2385%**. Прежний reference и более
ранний anchor0,38111 сохранены; файлы весов и SHA не изменились.

Общий заранее заданный promotion threshold >=0,25%MAE **не пройден**.
Поэтому status **NO_GO_RESEARCH**, новый manifest явно exploratory, reference
не заменяется. Не объявлять эту точечную прибавку большим подтверждённым релизом.
Paired locusCI(candidate−reference) **[-0,00094572; -0,00019432]**, но он descriptive
после предыдущего поиска на этой же validation, без независимого seed/holdout.

## Что проверено

**Измеренное дообучение всех используемых весов:** MAE+0,25MSE,2полные эпохи
на627661train, **1255322предъявления /2454updates**, BF16truebatch512, FP32validation,
LR1e-5/cosine/WD0/EMA, evalBN/dropout. Epoch1MAE0,37843085, epoch2MAE0,37872720;
RMSE0,57919763/0,57926500 хуже source0,57830655. Moderate улучшилась, strong
ухудшилась. Quality selector пуст, raw selector выбралepoch0. Проверено побайтовое
совпадение ВСЕХ raw-export tensors с исходными source weights. Новый обученный
checkpoint не продвигается. Это отрицательный итог этого рецепта, не доказательство
бесполезности measured labels вообще.

Исходный двухрежимный план не был допущен по runtime после реального профиля;
ни одной эпохи в нём не началось. Затем выполнен один полный balanced кандидат,
без MAE-only контроля: isolated причинного эффекта добавленного MSE не установлено.
Profile11,97560s сохранён и списан. Процесс получил SIGTERM после422,69241s,
источник сигнала неизвестен; сохранён точный step1000. Explicit resume восстановил
optimizer/EMA/RNG/loader с прежним cumulative cap. Обе эпохи завершены за
**947,50906s активного stage execution**, включая первый прерванный attempt;
с профилем **959,48465s** при общемcap1500s. Это не перезапуск с нуля/новый budget.
Полные receipts и nested output hashes проверены.

**Архитектурное перераспределение:** удалена21 457params scale-head, которую
mean-only forward не вызывает. Добавлены19 456DOF в projection rank-capacity56→64.
Новые входные направления инициализированы ортогонально row span старых factors
из собственного dense teacher projection, выходные columns0. До fit effective
rank остаётся56, функция сохранена в численной точности. Все существующие
используемые tensors после fit остались **неизменными**; обучение меняет только
добавленные factors (gradient masks, WD0).

Только32768train DNA ×16проходов,512cached updates/batch1024, fixed-own-ensemble MSE;
это524288calibration предъявлений, не16эпох полного train и не новые измерения.
2048train-probe исключены из repair. Encoder features двух views и expanded mean
хранятся только в GPU RAM. Best выбран по teacher-MSE train-probe, **не validation**:
0,00656227→0,00595653. Затем один reload/full-validation. Все данные/градиенты/ranks
этого этапа train-only; experimental targets не подменяются teacher predictions
в biological evaluation. Весь этап **53,93345s** наGPU0 приcap360s.
Cached/reloaded end-to-end maxdelta9,54e-7, старые weights и sourceSHA проверены.

MAE кандидата K562/HepG2/SK-N-SH: **0,38430175 /0,34911273 /0,39902037**,
ниже source во всех клетках. Weak0,24189125 и strong0,76200038 лучше source;
moderate0,36309335 немного хуже source0,36234039, но внутри прежнего0,5%guard.
Все source nonregression guards пройдены; NO_GO вызван минимумом величины MAE gain.

## Сравнение с Malinois — только эта validation

Malinois4 107 183params /MAE0,381824214 /RMSE0,569567066. Кандидат в2,00199раза
меньше, его средняя MAE ниже на **1,1382%**, все3cell MAE и weak/strong MAE ниже.
Descriptive locusCI(candidate−Malinois) **[-0,00796697; -0,00103875]**.
Но moderate0,36309335 хуже Malinois0,34744702, RMSE0,57692741 тоже хуже.
Pearson0,90685688/Spearman0,85191551 ниже Malinois0,91051781/0,85379602.
Старый compact1,884M всё ещё имеет лучшее strong0,75302644. Общего превосходства
по всем endpoints и нового test-результата нет. Test не читался ни в одном этапе.

## Скорость исполнения проверена отдельно

Подготовлен opt-in joint construct/RC batch с теми же weights/параметрами/тремяviews.
На CPU batch1 speedup1,251×, batch1280,938× (медленнее).
На GPU0 одинаковыеFP32/TF32 settings: batch1 **1,227×**, batch1281,009×,
batch5121,003×. Это resident-model timings без encoding/loading/transfer,
не доказанное ускорение batch serving или обучения.

Полная58811validation numerical проверка GPU дала meanpredictiondelta7,53e-5,
но maxdelta**0,00106454** при заранее выбранном max<0,001. MeanMAE delta всего
-0,000002405 — это rounding/исполнение тех же весов, **не новая learned quality**.
Статус **NO_GO_PARITY**, threshold не ослаблялся; runtime по умолчанию не менялся.
Точная математическая эквивалентность eval-функции не означает bit-exact GPU
арифметику при разных batch kernels. ОтчётыCPU/GPU и protocol сохранены.
GPU stage33,83308s/cap120s, только после завершения обучения. Не запускать
benchmarks одновременно с training для рекламного speedup.

## Веса и проверяемые результаты

Frozen reference: `configs/models/reg_lowrank_research_v2.json` (без изменений).
Новый **непродвинутый** кандидат: `configs/models/reg_lowrank_growth_research_v1.json`;
checkpoint`artifacts/reg_lowrank_growth_v1/candidate.pt`, SHA256
`49eee84e12562f0c00045322d20a032ea3b63144a130387c8e5e2e75ecf684bd`.
Самостоятельный loader`minimol.reg_growth_runtime.load_growth`, CLI
`scripts/predict_reg_growth.py` с теми же --checkpoint/--sha256/--input/--out;
три DNA в CLI smoke пройдены, исходные teacher weights для inference не нужны.

Основные receipts:

- `artifacts/reg_lowrank_measured_v2/{report,verified_summary}.json`.
- `artifacts/reg_lowrank_growth_v1/{report,verified_summary,initial_parity}.json`.
- `artifacts/reg_joint_rc_gpu_v1/{report,verified_summary}.json`.
- `artifacts/reg_joint_rc_cpu_v1/report.json`.

13новыхCPUtests PASS: measured loss/replay/optimizer/EMA/BN/guards/admission/export,
execution repair, joint-RC outputs/gradients/modes, zero-growth/gradient masks и
полный real-family cache→fit→standalone-reload. Ruff PASS. Receipts/inputs/nested
hashes проверены. Source/данные не перезаписаны; raw/cache/weights ignored,
новых внешних данных/кода, публикаций или Git commits нет. LOCAL_USE сохраняется.
Остаток исходного compute allocation **58452,91842s**, новых часов не добавляли.

Следующий конкретный резерв: count-only аудит нашёл21Conv/LowRankAffine→BN пары,
которые в eval потенциально позволяют убрать8384params через folding. Вместе
с rank64→68 (+9728params) гипотетический размер **2 052 900**, внутриcap2 053 591.
Это **ещё не реализовано и не проверено**: сначала математические/численные
folding tests для dense/depthwise/lowrank/skip+BN, затем full-validation parity;
только после этого новая train-only capacity проверка с закреплённым source.
Не продолжать неудачный measured рецепт просто увеличением epochs и не считать
rounding drift улучшением биологии. Ни новых fit, ни folding после отчёта не было.
