# Измеренное дообучение после успешного сжатия

Пользователь разрешил продолжать улучшения. Frozen reference — модель
2 053 557params /MAE0,378018638, manifest `configs/models/reg_lowrank_research_v2.json`,
checkpoint SHA437872df…db833fa. Исходные веса/результаты и предыдущий anchor
сохраняются. Новый эксперимент не меняет архитектуру, ranks, ensemble blend
или parameter count; inference не требует дополнительных моделей.

Цель — выйти за ограничение чистого копирования teacher на moderate/RMSE.
Full teacher сам уступает Malinois в этих endpoints. Здесь используются реальные
три MPRA targets на **всех627661train**, исходная58811validation, прежний QC/split.
Новых данных, teacher targets, test inputs/labels или Malinois supervision нет.

Две заранее заданные matched arms: measured_MAE и measured_MAE+0.25measured_MSE.
Общий source/seed11/loader/actual batch/LR/epochs/precision/EMA. MSE добавляет
градиент0.5*error до усреднения и сильнее штрафует крупные ошибки; улучшение
обобщения — гипотеза, не математическая гарантия. Для обеих **2полные эпохи**,
AdamW1e-5/WD0/cosine/clip1, BF16 truebatch выбирается только по speed/memory
из256/512. Обновляются все используемые mean-function веса обеих ветвей;
неиспользуемый scale-head frozen, но всё ещё учтён в размере.

Дифференцируется именно deployment mean со всеми тремя views. Модель в eval:
dropout выключен, BN running buffers фиксированы. EMA0.999**(actual_batch/128),
поэтому хвостовые маленькие batches учтены. Отбор и final inference FP32.
Оценка initial source и в конце каждой полной эпохи. Raw minimum-MAE включает
epoch0; он не выдаётся за новое улучшение. Отдельный quality selector предпочитает
минимальный RMSE среди checkpoints, которые имеют MAE<=reference, прежние
cell/weak/moderate/strong/RMSE<=1.005reference и либо >=.25%MAE gain, либо
одновременно >=.5%RMSE и >=.5%moderate gain. Без такого checkpoint quality=null,
а не подставной выигрыш. Старый legacy guard относительно1.884M и сравнение
Malinois сообщаются отдельно, не заменяются новыми research gates.

Это validation selection по заранее фиксированным2arms×2epochs, а не независимое
подтверждение. В отчётах raw/quality, все эпохи, paired locusCI, клетки/страты/RMSE.
Test не читается. Статистические интервалы descriptive после прошлого поиска.

Один shared cap **1200sGPU0** внутри прежнего remaining59500,169610942s,
new allocation0. Истинный BF16 training profile disposable weights определяет
batch, затем admission всех двух эпох **обеих** arms с1.3margin+270sfinalization.
При нехватке времени NOT_ADMITTED, без изменения horizon. Профиль не сохраняет
обновлённые веса. На каждом250update и границах эпох atomic resume с optimizer,
EMA, selectors, RNG и ReplayStream. Explicit--resume только с теми же hashes,
recipe и cumulative cap; никакого автоматического повторения. Wallcut не
считается завершённым обучением. Partial сохраняется и помечается incomplete.

Source/config/tests/protocol и cache/source/reference hashes фиксируются до
запуска. Проверяются baseline parity и reload каждого export на полной validation.
Weights/data ignored/LOCAL_USE; публикации и нового allocation нет.
