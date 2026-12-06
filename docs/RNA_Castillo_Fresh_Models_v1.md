# RNA Castillo37k: fresh training, reserved test and native inference

Обновлено 6 декабря 2026. Это новая линия весов на Castillo-Hair2024 CC-BY-4.0,
а не переименование прежних LOCAL_USE RNA-весов. Авторские таблицы, код и веса
в пакет не включены. Обзор прав: `LICENSES/CastilloHair2024_New_Only_Training_Review_v1.md`.
Собственные новые тензоры Apache-2.0: точные SHA в `configs/rights/model_weights_v7.json`.

## Что обучено

Новые TRAIN126595 / validation31612 из заранее выделенных development-групп.
Ни Sample2019-данных/весов, ни teacher/distillation, ни consumed transfer-меток.
MRL в исходных ribosomes_per_mRNA; N25 — авторский MRL_avg, N50 — MRL.
Скалярные mean/std обучены только на TRAIN. Точные directional ACGT25/50nt,
никаких RC/искусственных оснований. HEK293T/eGFP/unmodified U, random-end
контекст нового исследования. Старая модель была cross-leader transfer;
эти новые модели обучены в новом контексте. Их MAE нельзя смешивать в одну
таблицу улучшения с прежними transfer-результатами на другой выборке.

Шесть fresh Xavier запусков: gated37153 и локальная Optimus-style reference474681,
seeds11/29/47, по30 эпох с одинаковыми batch/order/data/Adam0.001/MSE и clip5.
Batch1024 выбран по synthetic throughput, а не качеству/test. Выбор лучшей
полной эпохи по pooled validation MAE, все seed сохранены. 37k/475k вместо
прежних63k/714k: не нужны100nt позиции readout, поскольку новый контракт только25/50nt.

Исходный deterministic dilated backward оказался узким местом. Homogeneous
length buckets, fused GroupNorm на действительных позициях и dense zero expansion
дилатированных весов сохраняют функцию и обучаемые параметры. Выходы и градиенты
проверены против masked реализации. Это оптимизация вычислений, не доказательство
качества по synthetic. Actual30epoch fits: 13.15–13.39s compact против48.33–49.23s reference.
Память ограничена35% GPU0; GPU1 не использовалась.

При30 эпохах ensemble validation MAE .49933552 против .49630661 reference.
Все compact best epochs29/30, reference10/11/12; поэтому отдельный заранее
зафиксированный этап продолжил только три compact траектории до90 без сброса
Adam/RNG/scaler. Дополнительных гиперпараметров/архитектур не искали.
Лучшие эпохи49/49/45, ансамбль validation .48721065, reference .49630661.
Бюджеты обновлений90 vs30 различаются: это сравнение конечных рецептов, не
изолированный причинный эффект архитектуры. Обе стороны сохраняют лучшую VAL эпоху.
Вся численная fit/validation работа заняла265.44s наGPU0, без загрузки данных
и накладных расходов запуска. Все fits завершены; фонового train нет.

## Однократный резервный test

Контракт `configs/research/rna_castillo_fresh_test_v1.json` заморожен после
завершения моделей, до первого численного декодирования test MRL. Все22844
предсказания шести моделей и фиксированных средних сначала записаны на диск.
Затем отдельный процесс впервые прочитал численные test-метки. Никакой
перекалибровки/подбора на них. Verifier повторил метрики/1000 bootstrap draws
из cached labels, не перечитывая raw outcomes. Резервный test теперь CONSUMED.

Основной N50:14993строки/14945sequence-derived группы.
Gated111459ensemble MAE **.51798689**, reference1424043ensemble **.53355610**:
**2.918% ниже**, paired group delta−.01556921,
CI95[−.01992570;−.01080586]. RMSE .69140614 vs .70968411;
Spearman .86237212 vs .85880970. Все три одиночные пары seed имеют ниже MAE.
Fixed single11 MAE .54382575 vs .55479730; отдельный single superiority interval
не объявлялся основным критерием. Не выбирать best seed по этому test.

Вторичный N25:7851строка, MAE .43303391 vs .43295272;
deltaCI[−.00361377;.00374669]. Superiority не подтверждена; RMSE/Spearman
тоже не дают победы во всём. Размер:single37153 vs474681,ensemble111459 vs1424043,
**12.78 раза меньше в обоих сравнениях**, три модели ансамбля считаются полностью.

Это резервные группы той же работы/контекста, а не независимая лаборатория.
Группы — suffix25 exact/Hamming1 компоненты, не реальные gene IDs и не доказательство
отсутствия любой глобальной гомологии. Интервал условен на фиксированные шесть
моделей и эксперимент; не включает неопределённость будущих тренировок. Reference
обучена нами; это не benchmark опубликованных авторских весов и не SOTA.

## Использование

Нативный пакет:
`artifacts/rna_castillo_bundle_v1/build_agent_run/package/bundle`.
Содержит три own tensor файла, TRAIN нормализацию, MODEL_CARD, SOURCE_NOTICE,
Apache2 текст и SHA manifest. Нет данных, оптимизаторов или training-кода.
Runtime `minimol.rna_castillo_inference` импортирует только numpy/torch и stdlib,
не research/source-data модули. Default — фиксированное среднее11/29/47;
`--single` — заранее назначенный11. Значение — MRL, не вероятность.

JSON содержит ровно `context` и `sequences`. Context:
`cell=HEK293T`, `reporter=eGFP`, `chemistry=unmodified_U`,
`leader=CastilloHair2024_fully_random_end`. Sequences: список1..4096 точных
ACGT строк25/50nt. U/lowercase/N/другие длины и другие assay contexts отвергаются.

```bash
minimol-rna-castillo predict BUNDLE --input INPUT.json --out predictions.json
minimol-rna-castillo predict BUNDLE --input INPUT.json --out single.json --single
```

GPU→native replay32VAL/model: max8.24e-7 single/5.49e-7 ensemble.
Wheel установлен в отдельный target и запущен вне checkout: native single/ensemble
и установленный CLI дали точное совпадение. Использованы existing venv dependencies,
это не fresh dependency resolver test. Публичных загрузок не было.

Агенту доступны train/continue и их verify, fresh.predict/assess/verify,
bundle.build/native.predict под `rna.castillo.*`; всего260 typed операций API,
не260моделей. Исторический all-input assessorv1 по-прежнему не запускать.

## Доказательства и продолжение

TRAIN30 verification: `artifacts/rna_castillo_train_v1/verify_agent_run/verification/report.json`.
Continuation verification: `artifacts/rna_castillo_continue_v1/verify_agent_run/verification/report.json`.
Test: `artifacts/rna_castillo_fresh_test_v1/assess_agent_run/assessment/report.json`.
Test replay: `artifacts/rna_castillo_fresh_test_v1/verify_agent_run/verification/report.json`.
Native/installed: `artifacts/rna_castillo_bundle_v1/build_agent_run/package/report.json`
и `artifacts/rna_castillo_bundle_v1/installed_probe.json`.

Сохранить текущие модели/протокол/test без следующего HPO по нему. Следующая
RNA-задача — новый reviewed assay context/leader/chemistry или лаборатория,
с фиксированной оценкой переноса. Для сравнения с авторами — отдельно проверить
исходный preprocessing/split/веса, не переносить цифры reference в published benchmark.
Параллельная очередь других био/молекулярных направлений сохраняется в
`configs/research/bio_next_stage_v32.json`; actor/REINFORCE не нужен.

Raw/data/artifacts/weights игнорируются Git. Текущий worktree/index audit чист;
history audit всё ещё находит исторический `:memory:.ses`. Его staged deletion
не удаляет содержимое из старых коммитов. История не переписывалась; перед
публичным push нужно отдельно решить этот вопрос. Ни push, ни upload не выполнены.
