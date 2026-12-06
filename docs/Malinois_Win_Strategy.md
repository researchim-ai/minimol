# Стратегия превосходства над Malinois: сначала рецепт, затем компактность

Обновлено19ноября2026. Приоритет пользователя: не расходовать время на произвольные
перестановки блоков. Допустимый финальный размер теперь до4107183parameters
(измеренный Malinois); меньший размер предпочтителен. Старый обязательный предел1M
сохраняется для уже запущенных экспериментов, но не ограничивает новый план.
Нет гарантированных100% улучшений; гарантируемые вещи — воспроизводимость,
прозрачные расходы, корректное сравнение и заранее определённые условия остановки.
Это исполнимый план следующего этапа, НЕ уже реализованный NAS/новая очередь.

## Отправная точка и конкретный разрыв

GatedReg915375 +L1/assayKL/Brier: inner development Brier0.08237997, macroMAE0.39016137.
На общем specialist author-validation4096: Brier0.08529159, MAE0.41606946.
Malinois на тех же4096: Brier0.07661530, MAE0.36734735.
Нужно снизить текущую ошибку на11.71%MAE/10.17%Brier только для паритета.
Числа между двумя выборками не сравнивать. Artifact источники:
artifacts/reg_gated_loss_gpu0_v1/comparison.json;
artifacts/gated_loss_malinois_v1/result.json.

Исходный GatedReg vs1.089M/1.978M дал небольшой development выигрыш; attention
и GRU не улучшили основные метрики. CellReg отвергнут по времени, а не качеству.
В loss ablation эффект есть, но совместно менялись тип activity loss и его баланс
с Brier. Прежние эксперименты недостаточны, чтобы объявить CNN универсально лучше
attention или доказать, что конкретные gates являются причиной улучшения.

## Что переносим из исследований

1. DREAM/PrixFixe: сочетание preprocessing/trainer/core/head существенно; один
core не доминирует во всех сочетаниях. Для нас: сначала сопоставить training recipe,
а не переименовывать CNN в следующую архитектуру.
https://www.nature.com/articles/s41587-024-02414-w
2. RegNet (CVPR2020): искать небольшое структурированное семейство сетей вместо
отдельных произвольных экземпляров. Для нас: ограничить стадии, ширины, глубину,
readout; запрещён широкий cross-product всех мыслимых модулей.
https://openaccess.thecvf.com/content_CVPR_2020/html/Radosavovic_Designing_Network_Design_Spaces_CVPR_2020_paper.html
3. EfficientNet: совместное масштабирование нескольких измерений архитектуры.
Для DNA не копировать image resolution scaling: длина200bp имеет биологический
смысл. Масштабировать width/depth и допустимое pooling, мерить FLOPs/latency.
https://proceedings.mlr.press/v97/tan19a.html
4. Hyperband/BOHB: распределять ресурсы между кандидатами, продвигать перспективных.
Это экономит поиск, но не гарантирует, что короткий run правильно ранжирует сети.
https://jmlr.org/papers/v18/16-558.html
https://proceedings.mlr.press/v80/falkner18a.html
5. NAS reproducibility: простой random search — обязательный ориентир; сложный
weight-sharing search не автоматически лучше. Здесь не строить DARTS/supernet
или zero-cost ranking без проверки связи с окончательным качеством.
https://proceedings.mlr.press/v115/li20c.html
6. DEGU (7января2026): ансамблевые знания и uncertainty можно переносить в одну
геномную модель. Для нас это отдельный путь уменьшения уже сильного решения;
не обещание, что копирование одного Malinois позволит превзойти его.
https://www.nature.com/articles/s44387-025-00053-3
7. Авторские Malinois код/weights и training параметры:
https://github.com/sjgosai/boda2
Модель/weights/model code MIT, остальной repo AGPL; использовать только проверенные
разрешённые компоненты. Это не даёт автоматически права публикации исходных данных.

## A. Закрыть различия протокола до новой архитектурной кампании

A1. Зафиксировать baseline: официальный pretrained Malinois и наш лучший checkpoint.
Общее evaluation/calibration, одинаковые объекты/маски/порядок assays; rawMAE отдельно
от probability calibration. Считать параметры ВСЕХ inference компонентов и latency,
включая RC averaging. Авторский Malinois здесь использует600bp construct + fullRC.
Наш200bp predictor и двухпроходный авторский runtime не вычислительно эквивалентны.

A2. Проверить: input flanks/границы insert, strand convention, label transforms,
train examples/exposures, optimizer updates, batch size, warmstart, scheduler,
checkpoint criterion. Flanks — константы конструкта, не новые биологические метки;
они могут менять boundary effects, но нельзя заранее считать их источником выигрыша.
Известно: source-parity668946 объектов,1,943,790 observed cells подтверждена.
Это не доказывает идентичность исторического MPRA_ALL_v3 или parent pretraining.
Warmstart официального checkpoint известен, источник parent данных — нет.

A3. Получить доступный training recipe Malinois; выполнять воспроизводимую
адаптацию с явными отличиями, не называть её точным воспроизведением warmstart.
Сначала CPU unit/small-overfit/gradient checks, затем один ограниченный GPU pilot.
Если архитектура Malinois с корректным доступным recipe тоже сильно проигрывает
официальным весам, исследовать optimization/exposure/initialization до большого NAS.
Цель — диагностировать причину разрыва, не задерживать месяцы ради baseline.

A4. Проверить обучаемость MAE без ущерба Brier: activity objective задаёт полезную
задачу, probability objective — отдельное ограничение. Для нового search зафиксировать
primary macroMAE, Brier guardrail<=+1%relative к matched reference; одновременно
сохранять лучший Brier checkpoint как secondary, без выбора между критериями по
outer benchmark. Предыдущие frozen runs и их Brier selection не менять.

## B. Конкретное семейство кандидатов

Первый выбор: residual CNN с общей motif частью, стадийным увеличением каналов,
поздним умеренным pooling и малыми assay-specific ветвями только после общей дорогой
части. Последние shared convolutions НЕ вычислять трижды, как в дорогом CellReg.
Position-preserving readout с ограниченной проекцией; sigmoid/softplus probability
head отдельно. По умолчанию canonical strand; RC only если протокол/пилот поддержат.
Это гипотеза, не доказанная новая SOTA архитектура.

Три целевых бюджета: ~1M, ~2M, <=4107183. Точный count измерить перед любой заявкой.
Не начинать с ограничения1M любой ценой: сначала показать достижимое качество при
бюджете конкурента. Для общей normalization проверить одну пару GN vs корректный
masked BN при фиксированном effective batch. GN может менять информацию о глобальном
уровне активаций, но это гипотеза, не найденный баг. BatchNorm требует проверки padding,
running statistics, mixed-length batches и batch1 inference.

Первый маленький поиск состоит из6predeclared configurations, НЕ полного декартова
произведения:2training recipes на фиксированном сильном backbone; затем4варианта
семейства по итогам первого screen. Recipe alternatives ограничить проверенными
LR/scheduler диапазонами и явным objective, а не скопировать yeastLR/batch без адаптации.
Включить текущий лучший GatedReg как готовый anchor, а не снова обучать ради отчёта.
Архитектура/recipe/normalization одновременно меняются только как whole-recipe search;
причинное объяснение улучшения требует отдельного matched ablation.

## C. Поиск с ограниченными ресурсами

До запуска составить единый cost ledger и manifest всех кандидатов. Профиль2epochs
только для скорости/памяти, не для ранжирования качества. Текущий общий бюджет не
сбрасывать. План нового размера не означает разрешение неограниченного GPU времени.

Предлагаемые ступени8->24->60epochs при одном заранее фиксированном60epoch schedule:
6кандидатов до8,3до24,1до60. Продолжать тот же checkpoint/optimizer/RNG/scheduler,
не запускать новый cosine schedule на каждой ступени. Это132candidate-epochs против
360при6полных runs, но НЕ гарантия63% экономии walltime: размеры/скорости различаются.
Profiling, evaluations, failed attempts, repeats и дополнительные seeds оплачиваются
отдельно из того же ledger. До исполнения подставить измеренные seconds/epoch.
Если не вмещается остаток, уменьшить cohort/число финалистов; не запускать долг.

Проверить ранжирование коротких runs на исторических сопоставимых траекториях;
трёх завершённых60epoch-budget семейств недостаточно для уверенной оценки.
Не объявлять slow learner проигравшим по1–2epochs. Один резервный кандидат с ещё
падающей validation curve допустим только если его стоимость заранее включена;
не продвигать его сверх лимита по впечатлению. Ошибки/OOM отсеивать сразу.

Выбирать по frozen inner-dev policy: MAE primary + Brier guardrail + latency/cap.
Не выбирать по author-validation4096, который уже многократно открыт. Не использовать
MAE/Brier с разных выборок для единого ranking. Не переносить latency статуса batch128
на deployment batch1 без измерения. Не выдавать меньшее число параметров за меньшую
стоимость автоматически.

## D. Учитель и сжатие — только при доказанном выигрыше

Если <=4.107M solution уже лучше, обучить меньшие1M/2M версии supervised, затем
контролируемо добавить distillation от лучшего teacher/ансамбля. Минимизировать
teacher prediction error вместе с реальными observed labels; uncertainty weighting
допустим только при проверенной calibration. Teacher-generated mutations не
экспериментальные измерения. Synthetic budget и compute teacher учитывать отдельно.

Критично: опубликованный Malinois видел наши inner-dev объекты на своём training.
Его distillation может перенести информацию об этих метках, даже если teacher
вызывается только на student train. Такой inner-dev результат нельзя считать
teacher-unseen. Для честной teacher/student проверки нужен собственный teacher,
обученный только на train, или внешний holdout, которого не видел НИКТО из teachers.
Distillation может улучшить student, но повторение одной biased teacher функции
не доказывает превосходство над teacher на реальных измерениях.

## E. Что считать победой и когда прекратить направление

Release target: минимум2%relative улучшения macroMAE и Brier против frozen Malinois,
paired group-bootstrap верхняя граница delta<0, несколько training seeds без
выбора удачного seed, per-assay MAE regression<=3%, params<=4107183. Малую версию
оценивать на Pareto quality/params/latency, не скрывать ансамбль в подсчёте.
Это критерий решения, не прогноз достижимого эффекта. Для независимого claim нужен
новый заранее отложенный study/набор: старый chromosome test уже использован,
author-validation также открыт и использовался автором для development.

После двух полных финалистов без существенного прогресса на inner-dev не добавлять
ещё блок: проверить data coverage/replicate noise/label consistency и доступное
functional pretraining. Дополнительные assays не смешивать без task/study heads.
Известные права LOCAL_USE сохраняются. Noise ceiling не выдумывать без replicates.

## Следующие действия агента

1. Текущий Pos8run разрешён и уже работает; не менять его source/schedule задним числом.
2. Не добавлять новых длинных followers по старой цепочке. Применять этот план вместо
бесконечной последовательности архитектурных догадок.
3. Завершить протокольную матрицуA и измерить candidate counts/costs; сформировать
costed search manifest только на реально оставшийся budget после Pos8.
4. Реализовать training/checkpoint promotion и tests сохранения optimizer/RNG/LR
перед многоступенчатым search. Эти возможности НЕ объявляются уже готовыми.
5. Отчёт: исходная гипотеза, контроль, ресурсы, результат, решение; любые отрицательные
результаты сохранять. Никаких обещаний100% выигрыша.
