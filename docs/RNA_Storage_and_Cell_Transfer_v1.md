# RNA: компактное хранение и следующий экспериментальный контекст

6 декабря2026. Продолжение `RNA_Castillo_Fresh_Models_v1.md`.
Новых fit0,нового чтения test/transfer-меток0;исходный FP32пакет сохранён.
Публичных upload/push нет. Новые веса — варианты хранения прежних трёх моделей,
не новые архитектуры и не дополнительная победа на независимом test.

## Результат сжатия

Выбран **FP16 для Conv/Linear матриц**,bias/norm/gates остаютсяFP32.
При загрузке параметры декодируются в FP32;вычисления обычные CPUFP32.
Это уменьшение файлов/трафика,не обещание меньшей liveRAM,latency или INT8compute.
Число параметров сохраняется:37153single /111459fixed11/29/47ensemble.

Три сериализованных tensor-файла: **241203bytes vs461160bytes**,в1.91раза меньше.
Весь каталог с карточкой/notices/manifest:261557 vs475963bytes,в1.82раза меньше.
Форматы изучались в двух отдельных frozen-протоколах,все результаты сохранены:
all-Q8 → отказ;затем фиксированные FP16 и Q8Conv+FP16Linear → выбран FP16.
Сначала проверяются все критерии для каждого seed/когорты,потом минимальный размер
среди прошедших;MAE не используется для поиска лучшего seed/формата.

Критерии до расчётов:каждый seed11/29/47 и фиксированный ensemble,обе N25/N50,
относительное ухудшение MAE≤0.5%,p99 абсолютной разницы предсказаний≤0.05MRL.
Для all-Q8 размер≤40%исходного,для менее агрессивного второго этапа≤65%.
Пороги точности не смягчались. Все31612VAL строки,нормализатор только прежнийTRAIN;
quantization статистики считаются только по весам,без calibration fitting.

FP16:максимальное ухудшение MAE по seed/cohort **0.004581%**,
наибольшая p99разница **0.001494MRL**. PooledensembleVALMAE .48720977
vs исходная .48721065;разницу не интерпретировать как новый выигрыш качества.
EnsembleN50VALMAE .51929764 vs .51929631,N25 .42579084 vs .42579594.
FP32testgain2.918% остаётся результатом исходного FP32пакета;
этот этап не измерял testкачество сжатого варианта и не переносит его автоматически.

All-Q8:135351bytes/29.35%исходного,но p99дрейф достигает .083392MRL
у seed29/N50. Mixed:210831bytes/45.72%,но p99 .083023MRL у seed29/N50.
Средняя MAE и размер у них проходят,tail-критерий отдельных моделей — нет.
Оба отказа сохранены;publicpredict отвергает FAIL-артефакты. Сжатая FP16версия
доступна отдельно;основная FP32модель не заменена.

## Использование и проверки

Пакет:`artifacts/rna_castillo_storage_v1/build_agent_run/study/fp16/bundle`.

```bash
minimol-rna-castillo-storage BUNDLE --input INPUT.json --out predictions.json
minimol-rna-castillo-storage BUNDLE --input INPUT.json --out single.json --single
```

Тот же строгий JSON контракт:contextHEK293T/eGFP/unmodified_U/
CastilloHair2024_fully_random_end,список1..4096directionalACGT25/50nt.
--single означает fixed11;default — арифметическое среднее11/29/47.
Ни RNAU/lowercase/N,ни другие длины,ни клеточный контекст не исправляются молча.

Verifier пересчитал VALметрики/пороги/размер/выбор,побитно восстановил оба
формата из прежних FP32весов и повторил32VALпредсказания на каждый seed/формат.
Установленный wheel вне checkout:single/ensemble/CLI совпадают точно,
research/training-модули не импортируются. Повреждение веса и два отказавших
пакета блокируются. Existing venv dependencies reused,неfreshresolver test.
Только новые производные собственные веса Apache2 по model_weights_v8;
sourceCCBY4и права старых весов не менялись.

Доказательства:

- `artifacts/rna_castillo_q8_v1/build_agent_run/package/report.json` — отрицательный Q8.
- `artifacts/rna_castillo_q8_v1/verify_agent_run/verification/report.json` — его проверка.
- `artifacts/rna_castillo_storage_v1/build_agent_run/study/report.json` — оба новых формата.
- `artifacts/rna_castillo_storage_v1/verify_agent_run/verification/report.json` — verifier.
- `artifacts/rna_castillo_storage_v1/installed_probe.json` — установленный runtime.

## Перенос в другой клеточный контекст

Первичная работа описывает MRL/eGFP данные HepG2/T cells с постоянным25ntлидером
и50ntпеременным участком. Это новая клетка **и** другой leader,та же группа,
не independentlab. См. `LICENSES/CastilloHair2024_Cell_Transfer_Review_v1.md`,
https://pmc.ncbi.nlm.nih.gov/articles/PMC11189900/ и авторский CC-BYrecord
https://zenodo.org/records/11398662 . Нельзя обойти publicHEK-only contract,
подставив другое имя клетки или объявив переменный участок целым75ntUTR.

Новый `rna.context.headers` использует pinned cachedZIPdirectory,только три
allowlistedCSVheader,HTTP206с точнымContent-Range,лимит40000HTTPbytes и короткие
connect/readtimeout5/8s. Он не распаковывает таблицы,не читает численные метки,
не запускает фит. Процесс runnerSUCCEEDED означает запись receipt,а не готовность
данных. Текущий результат: **INCOMPLETE_NO_TRAINING_DATA/NETWORK_TIMEOUT**,
0HTTPbytes/0headers/0новых таблиц. Это реальная зависимость от сети,не результат
оценки модели. Ранее были два ad-hoctimeout запроса;после boundedreceipt больше
автоматических повторов не было. Частичные headers не доказывают CRC/MD5.

После доступности источника агент должен:

1. Повторить `rna.context.headers` с `configs/research/rna_context_headers_v1.json`
   в новый out;проверить receiptstatus,а не только exitcode.
2. Подтвердить наличие UTR/sequenceIDs и mapping колонок/replicates/readQC;
   если это только scatter-таблицы без sequenceIDs,не выдумывать row-matching.
3. До численных меток выполнить overlap/Hamming-suffix аудит против всех новых
   TRAIN/VAL/test/transfer inputs;учесть связь библиотеки с прежними Sample2019
   входами. Новый cell outcome не делает все RNAinputs новыми.
4. Зафиксировать отдельный cross-cell/cross-leader protocol и все шесть FP32моделей.
   Указать,какой участок представлен моделью и какие prefix/CDS эффекты не моделируются.
5. Сначала сохранить предсказания,затем декодировать только разрешённые outcomes.
   Никакого подбора по consumed22844test или44603transfer этого источника.

До этих проверок sourcecatalog записывает новый tasksource как REVIEW_REQUIRED,
а не готовый тренировочный dataset. Другие направления проекта остаются в
`configs/research/bio_next_stage_v33.json`. Новых RNAархитектур/HPOна текущемtest
не запускать автоматически. Actor/REINFORCE не требуется.
