# Folding и расширение encoder: два завершённых этапа

Получены две разные исследовательские версии. Их преимущества нельзя смешивать:

- **Эквивалентная folded rank64:**2 043 172params, MAE0,377478408 — та же функция,
  что у прежнего rank64 parent, с меньшим размером и проверенным ускорением.
- **Encoder mix20:**2 053 540params, MAE**0,377174765**, RMSE**0,576171171** —
  новый, немного более точный кандидат; его скорость отдельно не измерялась.

Frozen primary437872df… /MAE0,378018638 и старые checkpoints не заменены.
Новый quality кандидат имеет **NO_GO_RESEARCH**: накопленная MAE-прибавка к
primary **0,2232%**, ниже заранее заданных0,25%. К немедленному rank64parent
прибавка0,08044%. Доверительные интервалы descriptive и не отменяют этот threshold.
Нельзя округлять0,223%до0,25%, ослаблять бар или объявлять новый public release.

## Folding: реальное уменьшение и ускорение без learned quality gain

21construct affine→BatchNorm pair объединена в eval: dense/depthwiseConv1d,
pointwiseLowRankAffine и skip. GroupNorm/LayerNorm не изменялись. Убрано8384params:
**2 051 556→2 043 172**. Проверка всей58811validation в одинаковом FP32strict
(cudnn и matmul TF32 выключены) дала maxpredictiondelta**2,861e-6**,
mean**1,626e-7**, MAEdelta**−2,95e-9**. Это численная эквивалентность,
не улучшение от обучения. Historical source с прежним backend сохранён отдельно.

Interleaved GPU0 resident-model timings, одинаковые inputs/FP32/TF32 settings,
3warmup/12repetitions, без encoding/loading/transfer:

- Batch1:3,120→2,810ms, **1,110×speedup**.
- Batch128:49,330→45,524ms, **1,084×speedup**.

Эти8–11% относятся к **fold-only rank64**, не к обученному mix20 и не к end-to-end
web-serving. В отличие от прежнего joint-RC опыта, folding прошёл строгий full-val
numeric gate; прежний joint-RC NO_GO не пересматривался.

## Проверка projection rank68

Освобождённый бюджет позволил rank64→68:2 052 900params. Все старые folded
weights зафиксированы,9728новыхDOF,16calibration проходов по32768train,
512updates, отбор только по teacher-MSE на2048train-probe. Новые left columns
инициализированы0; source функция до обучения сохранена.

MAE**0,377461087** против strict-parent0,377478411; CI95(candidate−parent)
**[-0,00010422; +0,00006790]** включает0. Incremental и cumulative gates не
пройдены. Это не убедительный новый quality gain; кандидат сохранён без продвижения.
Весь fold+rank68 этап занял **106,71427s** наGPU0 приcap360s.

## Один дополнительный encoder-capacity опыт

После projection NO_GO зафиксирован адаптивный дополнительный опыт, не объявленный
заранее с начала всей кампании. Проверен другой bottleneck по прежним train-only
compression curves: средний multiscale gated mix был сжат доrank8.
Он расширен **8→20** при неизменной общей projection rank64. Добавлено10368DOF,
полный размер **2 053 540<=2 053 591**. Новые направления из собственного dense
teacher, new left0. Все прежние used tensors после fit остались побайтово неизменны.

Те же32768train/2048train-probe, source/teacher fixed, никаких новых измерений.
Кэшированы вход mix, residual skip, masks и construct mean; после изменённого mix
пересчитываются весь оставшийся encoder, positional pooling и головы. Кэш около
12,03GB только в GPU RAM, **не сохранён на диск**. Initial zero-output/cache
parity на2048train-примерах точно0. Native variable-length/mask семантика проверена.

Memory-safe профиль выбралbatch512:0,08738s/update, peak15,52GB. Все
**16проходов /1024updates /524288calibration предъявлений** выполнены;
это не16эпох по627661train. Fixed-own-ensemble MSE, AdamW3e-4/WD0/cosine/clip1,
seed11/FP32strict. Teacher predictions — surrogate targets, не biological truth.
Best по train-probe MSE:0,00595524→0,00567820, epoch16. Затем reload/одна полная
validation; final cache/end-to-end maxdelta**1,907e-6**.

Результаты на тех же58811validation:

- MAE**0,377174765** против parent0,377478408 и primary0,378018638.
- Клетки K562/HepG2/SK-N-SH: **0,38395863 /0,34879825 /0,39876742** —
  лучше rank64parent во всех трёх клетках.
- RMSE**0,57617117** против parent0,57692794.
- Weak0,24205474 немного хуже parent0,24189302, но внутри0,5%guard;
  moderate0,36287190 и strong0,76030610 лучше parent0,36308967/0,76200393.
- Parent nonregression gates пройдены. CI95 к parent
  **[-0,00055672; -0,00008989]**, к primary **[-0,00146767; -0,00034102]**.
  Однако минимум0,25%gain не пройден ни incrementally, ни cumulatively.

Stage завершён за **148,92463s**, cap360s. Суммарно два GPU stages255,63891s
(4,26min активного исполнения), исходный allowance не сбрасывался и не увеличивался.

## Malinois и пределы вывода

На этой же validation MalinoisMAE0,381824214, у нового mix20 ниже на **1,2177%**,
все3cell MAE ниже. CI95(candidate−Malinois) **[-0,00822964; -0,00138157]**.
Это одна многократно использованная validation, не новый независимый test/seed.
Test inputs/labels не читались. Размер примерно вдвое меньше4 107 183Malinois.

RMSE0,57617117 всё ещё хуже Malinois0,56956707; moderate0,36287190 хуже0,34744702.
Pearson0,90710603/Spearman0,85207613 тоже ниже Malinois0,91051781/0,85379602.
Старый compact1,884M имеет strong0,75302644, лучше нового0,76030610:
legacy guard остаётся failed. Ни универсальной superiority, ни release не заявляем.

## Воспроизводимость и продолжение

- Equivalent artifact: `configs/models/reg_lowrank_folded_reference_v1.json`,
  checkpoint`artifacts/reg_lowrank_fold_v1/folded_only.pt`.
- Новый непродвинутый кандидат: `configs/models/reg_lowrank_branch_research_v1.json`,
  checkpoint`artifacts/reg_lowrank_branch_v1/candidate.pt`, SHA256
  `ce097f1c9be009fc109e1a296c1810236200503ef4f284a92995f384d6010cb3`.
- Самостоятельный loader`minimol.reg_folded_runtime.load_folded`; strict-FP32 CLI
  `scripts/predict_reg_folded.py` с --checkpoint/--sha256/--input/--out. Оба реальных
  artifacts прошли CLI smoke на3DNA; исходные teacher weights для inference не нужны.
- Полные reports/verified summaries: `artifacts/reg_lowrank_fold_v1` и
  `artifacts/reg_lowrank_branch_v1`. Timings/parity находятся в первом runroot;
  дополнительные rank/correlation/CLI receipts —`artifacts/reg_lowrank_fold_cli_v1`.

11новыхCPUtests PASS/Ruff PASS: folding algebra/output/input gradients/режимы,
real-family cache/fit/reload, SHA-before-load, fixed gates/reference identity,
branch mask/tail semantics/старые weights/изолированное переиспользование schedule,
speed/memory admission без укорачивания horizon. Receipts, frozen inputs и вложенные
output hashes проверены. Старые источники/модели сохранены; новые raw data/архивы
не скачивались. Все weights/predictions ignored/LOCAL_USE. Публикации/Git commits нет.
Остаток прежнего allocation **58197,279513105s**; GPU1 не использовалась нашей работой.

В этом запросе новые fit закончены. Следующий содержательный вариант — не ещё
больше projection rank, а распределение того же бюджета10368DOF между
mix8→16 (6912params) **и output8→16 (3456params)** того же блока. После нелинейного
mix сейчас остаётся output rank8; это возможное второе ограничение, не доказанный
рецепт выигрыша. Сначала зафиксировать common folded source и сравнение с mix20
при тех же данных/updates/hyperparameters; подтвердить независимым seed до релиза.
Такой вариант **ещё не реализован/не обучался**. При реализации freeze old weights
ровно один раз и маскировать оба новых tensor pairs: два последовательных вызова
single-layer freeze helper отключат обучение первой пары. Порог0,25%не менять.
