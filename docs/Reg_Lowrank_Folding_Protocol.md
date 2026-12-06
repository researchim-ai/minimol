# Следующий этап: эквивалентный folded encoder и rank68 в том же cap

User requests further improvements. Source — frozen exploratory rank64
2 051 556params /validationMAE0,377478284 /SHA49eee84e…cf684bd. Он **не прошёл**
прежний minimum0,25%gain и не переименовывается в promoted model. Отдельный
primary research reference437872df… /MAE0,378018638 остаётся нетронутым.

Eval affine→BatchNorm folding в21construct pair: обычные иdepthwiseConv1d,
pointwiseLowRankAffine (fold в последнем left affine), bias/no-bias, skip пути.
Формулы W'=gamma/sqrt(var+eps)*W, b'=(b−mean)*scale+beta. Все running stats фиксированы;
train/batch-dependent BN отвергается. LayerNorm и GroupNorm **не** объединяются.
Folding удаляет8384params, folded-only rank64 имеет **2 043 172params** и должен
сохранять функцию. Это algebra/execution optimization, не новое biological learning.

Вторая заранее фиксированная версия использует освобождённый бюджет+остаток cap:
rank64→68, добавлено9728DOF, итог **2 052 900<=2 053 591**. Это на1344params больше
немедленного родителя, но в прежнем half-Malinois cap. Effective rank при старте64,
capacity68; новые left columns0, старые projection factors/bias сохранены,
right directions из собственного dense teacher residual вне старого row span.
Folding меняет представление encoder weights алгебраически; **после** folding все
эти веса фиксируются. Градиенты только новых4directions, прежние parts masks0/WD0.

GPU0 FP32strict: cudnn.allow_tf32=False и matmul.allow_tf32=False для source,
folded и grown одинаково. Это предотвращает смешение folding и TF32 kernel drift,
который уже наблюдался в joint-RC опыте. Сначала считаем **свежий source** и
folded-only на всей58811validation. Gate:maxpredictiondelta<1e-4,
mean<1e-5 и |macroMAEdelta|<1e-6. Сохранённый historical source с прежним backend
также остаётся отдельным reference; numerical drift не считается learned gain.
При failed parity — NO_GO_FOLD_PARITY и никакого fit. Source/criteria не меняются.

Затем cached train-only capacity repair: прежние32768train и2048train-probe,
probe/calibration исключены из repair. Fixed-own-ensemble MSE, AdamW3e-4/WD0,
cosine/clip1/seed11/batch1024,16полных calibration проходов/512updates. Не16эпох
всех627661train и не новые экспериментальные measurements. Encoder/heads frozen;
cache двух2048projection inputs и expanded mean только GPU RAM. Best выбирается
только по teacher-MSE на train-probe, включая zero-output init. Потом reload и
одна full-validation оценка выбранного grown export. Test не читается.

Две явно раздельные оценки: incremental>=0,25%MAE к rank64parent с прежними guards
и negative locusCI; cumulative>=0,25%к **фиксированному primary0,378018638**, negative
CI и guards к primary, плюс nonregression и negative CI относительно rank64parent.
Кумулятивный gate позволяет суммировать небольшие шаги, не изменяя primary и0,25%.
Legacy compact guard/Malinois endpoints сообщаются отдельно. Это один recipe bundle,
не доказательство единственного виновного слоя; известная validation/CI не новый
независимый test и не release. Оба baseline и folded-only artifact сохраняются.

Один360s stageGPU0 внутри старого remaining58452,918421171s, allocation0.
После preflight/cache реальный cached-step profile должен допустить все512updates
с1.3margin+90sfinalization. Нет сокращения горизонта, автоматических retries или
follow-on. Неполный fit не полноценный результат. Состояние исходных checkpoints,
new source/config/tests/protocol и data hashes закрепляются до GPU. Старые файлы
не редактируются. Веса и arrays ignored/LOCAL_USE, никаких внешних imports/release.
