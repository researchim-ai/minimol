# Исполнение принятого плана: A/B завершены, C/D запущены

Пользователь: «ну делаем» после плана от26ноября2026 с отдельным потолком
24GPUh на основную кампанию. Ниже фактическое исполнение, не результат качества C.

## A: EMA старых голов

Оба head-shuffle seed завершили16эпох + train-only median. Validation MAE:
seed11 **0,39830426**, seed23 **0,39821373**. Разница между двумя точками около
0,000091 против0,000633 в прежней паре; две точки не доказывают универсальное
снижение variance. Strong MAE0,83506786/0,83529288: оба чуть не достигают
прежнего1%strong-gain к исходнику0,84294802. Итог **NO_GO**, test не открыт.
Head-only поиск по этому encoder закрыт, другихdecay/LR/seeds не пробуем.

A1 остановился после profile из-за отсутствующего seed-parent каталога доfit.
A2 исправил создание каталогов без изменения тренера/рецепта. Отдельная ошибка
preflight: отсутствующий report у failed-parent; исправлена до snapshot A2,
консервативно списано5s. Все попытки и journals сохранены. A1cost105,47192s,
A2cost301,40443s, preflight5s; исходный capA1200 не сбрасывался.

## B: диагностический отчёт

Фиксированный Malinois/ours validation comparison58811, два прежних median
headseed, полная идентичность labels/sequencehash/locusgroups проверена.
Атрибуция одного seed (для второго направление совпадает):

- Weak: ours0,24751672, Malinois0,25967283 — мы лучше.
- Moderate: ours0,37887487, Malinois0,34744702 — мы хуже.
- Strong: ours0,83294687, Malinois0,77191514 — мы хуже.

Вклад в общий MAE-gap: moderate+0,01132474, strong+0,01078544,
weak−0,00562756; сумма0,01648262. РазбиенияGC/length/project приведены в
`artifacts/reg_gap_report_v3/report.json`; вклады разных представлений не
складываются между собой. Большой суммарный вклад GTEX обусловлен и его
размером43796строк, а не только большей ошибкой на объект.

На фиксированном SHA-order train-probe2048 ours0,22764555, Malinois0,23870412.
Однако на moderate этого train-probe ours0,23599301 хужеMalinois0,22259778.
Поэтому вывод не сводится к «ёмкости хватает»: есть generalization gap на сильных
и проблема обучения/веса moderate. Probe не использовался для model selection,
его строки сохранены в полном train.

B2 безопасно остановился: исходный locus ID не уникален для разных oligos,
one-to-one merge запрещён. B3 выравнивает project metadata по тем жеQC-строкам
и нормализованным последовательностям, проверяет полный порядок DNA. Метрики
не считались по ошибочному merge. B2cost5,38231s, B3cost6,18111s. Отчёт иreceipts
B3 проверены; оставшиеся **4334,45375s старого бюджета резервируются отдельно**.

## C/D: реальная новая архитектурная кампания

Реализованы ConstructRegV2: **1 884 227** и **3 602 819 параметров**, свежие веса,
полный600bp construct+insert mask,3стадииCNN,8регионов,3клеточныхMLP.
ВесьGosaitrain627661; по выводуB заранее зафиксирована active duplication:
932106предъявлений/эпоха, каждыйuniqueпример сохраняется. LossrawMAE, eval
равномерный. Это whole-recipe изменение, не доказанный причинный эффект одного
блока/sampling. Подробности: [ConstructRegV2_Campaign.md](ConstructRegV2_Campaign.md).

Шесть CPU-тестов новой семьи/тренера прошли, восемь тестов EMA/median/head
компонентов прошли, Ruff пройден. Реальный GPU interruption/resume smoke
на четырёх примерах подтвердил BITWISE совпадение всех student/EMA/best tensors.
Smoke веса удалены, его MAE не является качеством новой модели.

Кампания `artifacts/reg_construct_campaign_v1` запущена наGPU0, новый жёсткий
cap86400s. Она автоматически проходит1полнуюэпоху обоих размеров для стоимости,
затем admission полного60epoch/early-stop protocol с двумя дополнительными
freshencoderseeds победителя. Profile не ранжирует качество. При нехватке бюджета
допускается только2M с теми же3seed, либо NOT_ADMITTED, без урезания до6эпох.
Checkpoint каждые250updates, current/EMA/best/optimizer/RNG/exactloaderreplay.

Первый подтверждённый progress основной2Mсети:1500updates/192000предъявлений,
epoch ещё0 (первый полный проход не закончился). Это НЕ1500uniqueDNA и НЕ
результат сравнения сMalinois. Profiles/полныеfit/test ещё не завершены на момент
этой записи. GPU0 only, никаких параллельных обучений наGPU1.

Наблюдать execution/status.json, profiles/*.json, admission.json,
trials/<recipe>/seed_*/progress.json. Все source inputs заморожены. Новые данные
и веса не публиковались; никакого нового corpus download в этом исполнении нет.
