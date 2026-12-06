# ConstructRegV2: новая семья и полная кампания

26 ноября 2026. Пользователь принял план «качество → воспроизводимость →
компактность» ответом «ну делаем» после предложения отдельного потолка24GPUh.
Новая кампания фиксирует 86400s на GPU0, старый неизрасходованный бюджет
резервируется отдельно, не прибавляется и не сбрасывается. StageA/B оплачиваются
в старом ledger. Запуск — scripts/run_construct_campaign.py, --resume только
с тем же plan и cumulativebudget. Других GPU/скрытых повторов нет.

Две FRESH сети собственной реализации, без импорта teacher model weights:
construct_2m **1 884 227** параметров; construct_4m **3 602 819**. Оба меньше
Malinois4107183. Данные reporter-vector извлекаются как две literal300bp строки
из уже закреплённого источника без исполнения его кода. Это последовательности
конструкта, не новые измеренные labels. Реальные insert length1–200 не обрезаются.

Шесть каналов: A/C/G/T/N и insert mask. Реальный600bpconstruct, stem19,
три стадии по2inverted/depthwise residual blocks; dilation1/2/4, maxpool2после
стадии, lengths600→300→150→75, локальнаяRF278bp. Восемь positional regions,
общий projection384/512 и три приватных MLP64→64→1. Width128/192/256 expansion2
или160/224/320 expansion3. BatchNorm вCNN, LayerNorm вreadout. RC отражает
весь construct и маску, меняет только A↔T/C↔G, N/mask отражаются без перестановки.
Это проверяемая архитектурная гипотеза, не доказательство superiority.

Весь Gosaitrain627661, val58811, rawMAE/AdamWwd.01/LR3e-4/clip1/FP32/batch128,
одна warmup-эпоха, cosine до60эпох, EMA.999. Только train-means для начальных
выходных bias. В train случайный fullRCview например, вeval среднее двухRCviews;
дваforward входят в стоимость inference. Scale/Brier не оптимизируются скрыто.

По результату этапаB (до первого профиля C) зафиксирована одна sampling-гипотеза:
каждая из627661train строк встречаетсяодинраз,304445active(maxtrueactivity>=.5)
ещёраз, итого932106предъявлений/эпоха. Случайная fullRCview одна на предъявление,
а не дополнительное удвоение. Это заимствование семантики author active duplication
в собственной реализации, не изменение labels и не новыйdataset. Всеtrainобъекты
сохранены; нетinnerholdout. Оно МЕНЯЕТ эффективную train-цель против равномернойMAE:
validation/test остаются равномерными и имеют исходные cell/stratum guards.
Это whole-recipe сравнение, вклад одной sampling операции им не изолируется.
Именно эта политика применяется ко ВСЕМ размерам/seeds; стоимость входит вprofile.

Остановка: максимум60 илиpatience12 после минимум16полныхэпох. Никакой остановки
по2эпохам и нового warmup на продолжении. Step0 не выбирается вместо обучения.
Полный профиль1эпохи каждого размера — часть ТОГО ЖЕ training schedule, сохраняет
model/optimizer/EMA/best/RNG/точнуюпозициюloader иполнуюисторию. Quality не используется
для отбора по профилю. Последующий fit продолжает checkpoint до заданного завершения.

Admission резервирует оставшиеся59эпох обеих seed11моделей и60эпох каждого
из2дополнительных FULLencoderseeds победителя, плюс30%запас и600sоценки. Если
это не помещается, допускается только2M с теми же3полнымиseeds. Если и он не
помещается, NOT_ADMITTED_BUDGET, не урезать60эпох до6. Профиль>20GiB не допускается.
Зарезервированные дополнительные seeds исполняются только при достаточно хорошем
законченном seed11, иначеNO_GO иостатоксохраняется. Это не seed-hunting.

Качество: valMAE<=0.3780059722 (1%лучшеMalinois0.3818242143), cells не хуже
референса более1%, weak/moderate/strong не хуже более0.5%. Выбор между завершёнными
seed11 поvalMAE. Затем BOTH freshencoderseeds23/47 по тому же протоколу и тем же
guards. Только после успешных3seeds fixedseed11 проверяется на известномpublictest.
TestMAEtarget0.3419859037, pairedgroupbootstrap, cell/stratum guards. Report не
объявляет release даже при проходе известного test: внешняя независимаяпанель нужна.

Каждые250updates ипослеvalidation атомарно сохраняются student+EMA+best+optimizer,
Python/NumPy/Torch/CUDARNG, LRstep иepoch-startloaderstate+consumedbatches. Нельзя
продолжать с новымbudgetбезучёта потраченного. CPUтест реального fullconstructмоделя
сравнивает непрерывное обучение, остановку внутриэпохи и profile→resume: совпадают
student/EMA/best state иselectedvalidation. Это не гарантия битовойидентичности
разныхGPU/kernelверсий. Источникикода/данных/весов заморожены послеsnapshot.

Наблюдение: execution/status.json; profiles/*.json; admission.json;
Перед профилями дополнительно выполняется реальныйGPU interruption/resume check
на четырёх временных train/val примерах и2короткихэпохах. Сравниваются все
student/EMA/best состояния с непрерывным reference в допуске1e-6/rtol1e-5;
это не qualityexperiment и его веса удаляются. Все реальные профили затем
начинают заново на ПОЛНОМ train с исходным60epoch schedule.

trials/<recipe>/seed_*/progress.json иresume.pt. Первые значимыеqualityсравнения
после завершения протокола, не после1epochprofile. Report с outputhashes,
selection,тремяseed иусловнымtest; приNO_GO новыйteacher/датасет/архитектуры
не запускаются автоматически. Ошибки/OOM/прерванные попытки оплачиваются тем жеcap.
