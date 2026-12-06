# BassetSpatial-LR128: исполняемый эксперимент

23November2026. Продолжение после прерывания, по запросу пользователя.
Гипотеза и исследование: docs/Reg_Next_Architecture_Decision.md. Новый этап
artifacts/reg_spatial_lr_v1 после завершённого ExpandedReg; GPU0, GPU1 не трогать.

## Реализовано

SpatialLRReg1967983parameters, адаптация Basset/Malinois-family. Проверенный
Basset parent497c9289493865edd128acdf9cb412d75f043437c7a335e852cc3b1f3bbc6307:
conv1..3, BatchNorm, shared bias и shared normalization переносятся напрямую.
Shared linear2600→1000 заменён на2600→128→1000 без промежуточной нелинейности;
SVD-инициализация распределяет sqrt(singular_value) между двумя факторами.
Все MPRA task branches свежие. Published Malinois MPRA-предсказания и обученные
MPRA-веса не являются инициализацией/метками; author class/config служат схемой.
Parent shared pretraining exposure полностью не восстановлен; независимость
от всех held loci не обещается. Источник Basset и imported author code сохраняют
прежние лицензии/LOCAL_USE; raw/weights не включаются в git.

Сохраняется13×200позиционная карта и1000общих features, BatchNorm, корректная600bp
конструкция с фланками для actual insert1..200bp. Обучение stochastic full-construct
RC; inference среднее canonical/full-constructRC. Constant flanks не добавляют
новую sequence-specific геномную информацию. Deploy содержит одну1.968Mсеть,
но inference требует2проходов; скорость измеряется отдельно от числа параметров.

## CPU preflight на реальном parent

artifacts/reg_spatial_lr_preflight_v1/cpu.json:32реальные train DNA, ни одного
validation/test label в feature error. SVD сохраняет72.4249%квадратичной нормы
весов. Относительная RMSE выхода linear19.17%, после исходного BN/ReLU51.34%.
Это заметное изменение признаков, а не почти точное сохранение функции. PASS
означает конечность выходов/градиентов; он не доказывает качество или выигрыш.
BN при обучении использует текущие batch statistics и обновляет running stats.
Эти ошибки сохраняются в отчёте, не скрываются за процентом retained energy.

Тесты: full-rank toy reconstruction/bias, actual truncated-SVD error, точный перенос
conv/BN, свежесть task heads, padding/NaN/actual-length600bp и fullRC parity,
finite training и exact resume включая BN/optimizer/RNG, отказ принимать test и
singleton training BatchNorm batches, бюджет/память и закрытый test при NO_GO.

## Один заранее фиксированный рецепт

Полный public-author cache627661train/58811validation; все3конечныхSE<1.
Никакого нового inner holdout, новых данных или synthetic biological labels.
Seed11,16epochs максимум, patience5, true batch256 (не accumulation-имитация BN),
AdamWlr3e-4,weightdecay0.000343821, cosine16epochs, clipping1,bf16.
Нормированный(L1+5assayKL)/6; без Brier и EMA; uniform train без active duplication.
Это отдельный recipe bundle, а не isolated architecture ablation или точная
реконструкция исторической private MPRA_ALL_v3/author HPO.

Mixed-length insert batches корректны, потому что перед свёртками все становятся
600bp constructs. При train-tail из одной строки код отказывает вместо удаления
данных/неверной BN. В реальном наборе627661%256=205; все train rows сохраняются.
Validation selection — macroMAE всех58811строк с двумя ориентациями.

Profile1epoch того же16epoch schedule → runtime/memory admission → resume без
перезапуска. Профиль≤480s, peak<20GiB; прогноз15remaining×measured fit×1.2+60s
должен помещаться в3000s и остаток stage с резервом240s на сравнение.
Никакого автоматического продления/уменьшения horizon после profile.
16epochs — ограниченная проверка; отрицательный результат не доказывает потолок
этого семейства или достижение оптимального качества при полном новом обучении.

## Выбор и test

Референс — лучшая validation ExpandedReg0.409193596, а не старый compact0.41514.
Candidate допускается только если validation ещё>=0.5%лучше. До gate test source
не открывается. При NO_GO запись comparison.json содержит test_opened:false.
После PASS сравнение на тех же62582public test строках, exact IDs/y/mask parity
с frozen Malinois archive. MAE/per-assay, Brier с residual scales и temperature,
подогнанными только на validation, paired conservative-locus bootstrap.
Повторно используемый public test не является новым независимым holdout.

## Учёт времени и состояние

Наследуется фактический остаток reg_expanded_v1:3627.906315s до накладных
проверок новой очереди. Не reset, не новая GPU-hour reservation. Новый plan
содержит source hashes и original ancestor inputs; финальные receipts проверяются.
Код: train/admit/evaluate/follow_reg_spatial_lr.py, reg_spatial_lr_engine.py.
Не менять frozen source_snapshot после запуска и не создавать дубликат очереди.
