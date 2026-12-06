# Этап A: фиксированная пара EMA-head + train median

26 ноября 2026. Пользователь принял план Reg_Win_Plan_2026_11_26.md («ну делаем»).
Исполняется A в прежнем бюджете, до1200s из4757.89353s, новаяаллокация0, GPU0.
Результаты новой основной24hкампании не смешиваются с этим ledger.

Один исходный MSencoder, sameoriginal+residualheads, total1819506, trainable78292.
EMA0.999 после КАЖДОГО update только этих голов. RawMAE/AdamW3e-4/wd.01/cosine,
batch128,16полныхэпох. Оба shuffle11/23 выполняются независимо, не условно по
первому результату. Encoder иscale не меняются. Выборbest — EMAvalidationMAE,
затем train-only median offsets folded в существующий bias, как в завершённом
контроле. Экспорт одна сеть безEMA-копии, неensemble. Признаки толькоGPU RAM.

Atomic epoch snapshot: fullcurrent+EMAheads+best/opt/RNG/shufflegenerator/bestmu.
Resume exact от последней эпохи с прежним cumulativebudget. CPUтест проверяет
непрерывное и прерванное выполнение всех трёх состояний; код экспортирует только
EMA головы в исходный model graph. Маска/настоящиеDNA проверяются при коррекции.

Исходная rawbaselineval0.4005653, correctedcontrol0.4005775. Оба seed должны
пройти прежние own mean/strong/weak/moderate/cells guards, победить одинаково
скорректированныйcontrol, descriptivegroupCIupper<0. Сравнить среднее и разброс
с frozen raw-head+median11/23. Не искать другойdecay/LR/seed при NO_GO.
Если оба не проходят — закрыть head-only маршрут по текущему encoder.

Даже own-gates PASS не открываетtest. Основной Malinoisvaltarget0.37800597
сохраняется; этот этап вообще не содержитtestloader/evaluator. Дваheadshuffle
не считаются двумя независимымиencoderseeds. Профиль по времени допускает
оба16epochrun без сокращения горизонта. Старыеcheckpoint/пороги неизменяемы.
