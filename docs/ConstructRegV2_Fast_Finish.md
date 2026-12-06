# Короткое дообучение1.88M после замеров GPU

27Nov2026. Пользователь требует ускорить обучение большими батчами; ранее
отклонил длительные20hзапуски. Один stage с жёстким cap1800s на GPU0,
без дополнительных seed/автопродолжений. После8эпох либо patience3/min2,
либо wallcap экспортируется лучший вариант, исходник входит в кандидаты.

Измерены trainCPUcollate+transfer+forward+backward+clip+AdamW+EMA, 3warmup/12steps:
FP32/1283213ex/s, FP32/2563389, FP32/5123440; FP32/1024OOM.
BF16/1283861, BF16/2564515, BF16/5124718, BF16/10244752.
Это короткий steady-state замер, не обещание полной скорости epoch: validation,
checkpointing, редкие формы и прогрев добавят время. Память allocatedBF16/512
6.25GiB, BF16/102412.45GiB. Batch512 почтиравен1024по скорости, вдвое больше
optimizer updates за проход; не заполнять память ради самого процента.
AMP основан на штатном torch.autocast, trainloss/clipping/weights вFP32;
validation/export всегдаFP32/128, одинаковые2RCviews.
Справка: https://docs.pytorch.org/docs/stable/amp.html

Отдельная гипотеза EMA BatchNorm проверена только на16384traininputs (SHAorder),
без изменения весов и безtest: MAE0.38763014→0.40226144, NO_GAIN. Результат
сохранён artifacts/reg_construct_bn_v1; BNrefresh в рецепт НЕ включён.

Qualityrecipe: исходный завершённый лучшийcheckpoint0.38763014, все1884227
параметров обучаются; uniform full627661train, lr3e-5cosine8epochs, batch512BF16,
AdamWwd.01, clip1, trainwholeRCstochastic/eval2RCaverage. Никаких новых данных.
EMAdecay=.999**(actual_batch/128), чтобы размер батча не менял время усреднения
в единицах предъявлений (включаякороткиепоследниебатчи). Это отдельный короткий
finetune, НЕ продолжение недообученного uniformfromscratch60epoch run.

Цель: убрать activitysamplingbias через короткое равномерное дообучение уже
сильного encoder. Это гипотеза; гарантии победы нет. Для победы необходимо
пройти не только macroMAE, но и все прежниеcell/stratumguards; full3seed
и publictest пока не запускаются из-за ограничения времени. Если8эпох не
улучшают исходник, сохранить исходник и отрицательный результат.

State включает current/EMA/best/optimizer/RNG/ReplayStreamposition каждые100steps;
отдельная атомарная копияbest. Наwallcap резервируется90s для экспорта.
Explicit--resume сохраняет тот же cumulative1800s; новый budget не выделяется.
Замеры38.550114155s + BNdiagnostic27.482880846s списаны с остатка исходного24h;
старый отдельныйreserve4334s не используется. Источники и прошлые результаты
не редактируются. Test закрыт, публикации нет.
