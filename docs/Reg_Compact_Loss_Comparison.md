# Компактная ConstructReg: сравнение measured-label losses

27Nov2026. Запрос: улучшить одиночную модель и проверить, обучался ли Malinois
на MAE или RMSE. Это короткое сравнение функций потерь, не архитектурный поиск.

## Проверка оригинала

Точные сохранённые metadata опубликованного checkpoint находятся в
`artifacts/reg_recipe_audit_v1/audit.json`: `loss_criterion=L1KLmixed`,
`reduction=mean`, `alpha=1`, `beta=5`. Author criterion вычисляет
`(L1(pred,y) + 5*KL(softmax(y) || softmax(pred)))/6`. KL усреднён по объектам
**и трём клеткам**, а не только по batch. Это не чистая MAE и не MSE/RMSE.
Скрытый смысл KL — профиль активности по клеткам, не распределение вероятностей
экспериментальной ошибки. Softmax использует natural exponential исходных
log2FC-чисел: для воспроизведения loss не надо произвольно переводить их в ln.

Первичные ссылки: [официальный criterion](https://github.com/sjgosai/boda2/blob/main/boda/model/loss_functions.py),
[официальный training example](https://github.com/sjgosai/boda2#model-training).
README содержит пример, отличающийся split от checkpoint; для параметров нашего
компаратора приоритет имеет pinned checkpoint metadata. В коде есть переменная
`MSE`, но у класса L1KLmixed она содержит `nn.L1Loss`: имя не доказывает MSE.

В проекте author-style loss уже реализован и ранее математически проверен:
`reg_assay_objectives.py`, `tests/unit/test_reg_million.py`, method audit.
Он использовался в ранних Gated/transfer моделях. Нельзя объявлять его новой
универсальной находкой. Но текущий ConstructRegV2 обучался на raw MAE, затем
на MAE/KD и teacher-MSE. Последний teacher-MSE почти не изменил valMAE
(0.38618195 против прежней 0.38618071). Teacher-MSE не равен MSE к measured labels.

## Зафиксированный новый опыт

Один stage `reg_construct_loss_pair_v1`, GPU0, совокупный hard cap1200s,
без автоматического продолжения. Остаток исходного compute allocation наследуется
после вычета фактических477.92929475s предыдущей stage; никаких новых часов.

Две arms:

1. `measured_mse`: squared error к реальным train log2FC.
2. `author_l1kl`: точный normalized author-style L1+5KL к тем же train log2FC.

Одинаковые1,884,227параметров, исходный RC checkpoint SHA
`a3c8de23e8791084fdd1f06b5a7b05e27a1afbc6af64fabb4873b649368beeaa`, seed11,
627661train, uniform length-grouped sampler, stochastic full-constructRC,
3epochs, BF16/512, AdamW1e-4/.01, cosine3epochs, clip1, batch-correctedEMA.
Проверена совместимость common recipe с историческим L1 control. Исторический
контроль не перетренируется; новый прямой причинный контраст — MSE versus L1KL.
Это refinement, не обучение с нуля и не полный reproduction авторского optimizer,
pretraining, active duplication или warm restarts. Нормировка losses меняет
масштаб градиентов; её эффект входит в сравнение рецептов при фиксированном LR.

Перед запуском admission сверяет независимый BF16/512 throughput и actual
end-to-end duration завершённого same-shape3epoch пилота. Профиль с запасом20%
+120s, empirical2arms с запасом15%+30s; берётся максимум. Если целиком не помещается,
никакого укорачивания horizons. Под end-stage export зарезервированы90s;
незавершённая arm не считается проигравшей полноценному обучению.

Исходный checkpoint участвует в best selection. Только validation MAE определяет
best, дополнительно сохраняются per-cell/weak/moderate/strong MAE и macroRMSE
точного экспортированного best. Один seed/адаптивная история — не superiority proof.
Continuation promising: >=.25%MAE improvement над historicalL1 и прежним weakKD,
negative descriptive pairedlocusCI и guards<=.5%regression по клеткам/strata.
Отдельный обязательный reference gate остаётся Malinois validation0.38182421
и прежний target0.37800597. Здесь не подбираются blend weights/teacher predictions.
Никакого чтения test или обещания победы. Старые исходники и runs не меняются.

Команда: `PYTHONPATH=src .venv/bin/python scripts/run_construct_loss_pair.py`.
Resume только explicit `--resume` с тем же plan/source identity и оставшимся cap.
