# Домены Minimol и следующий проверяемый benchmark

Обновление 2026-12-01: [Tox21 measured panel](Tox21_Measured_Panel_v1.md)
реализует следующую проверку на отдельном original training источнике.
Старый четырёхзадачный аудит ниже сохранён; его NO-GO не относится к новой
трёх-assay панели Tox21. Научная новизна не заявляется.

Проверка первичных источников: 2026-11-30. Это адресный обзор основных и
соседних работ, а не исчерпывающий systematic review. Среди реализованных
доменов не найдено оснований заявить научно свободную область. Наличие
публикаций не означает, что задача решена во всех режимах; улучшение нужно
доказывать на конкретном протоколе. Полезный продукт и научная новизна метода
оцениваются отдельно.

## Что уже покрыто работами

- ADMET и молекулярный multitask: [TDC](https://tdcommons.ai/benchmark/admet_group/overview/)
  и [Chemprop](https://chemprop.readthedocs.io/en/latest/multi_task.html).
  Наши четыре головы и маскирование меток сами по себе не новая задача.
- Регуляторная DNA: [Malinois/CODA](https://www.nature.com/articles/s41586-024-08070-z)
  включает предсказание активности и дизайн CRE.
- Трансляция RNA: [Optimus5Prime](https://pmc.ncbi.nlm.nih.gov/articles/PMC7100133/)
  и [RiboNN](https://www.nature.com/articles/s41587-025-02712-x).
  Переход от50nt к полным mRNA сам по себе не создаёт новый домен.
- Перенос между assay: [CARA](https://www.nature.com/articles/s42004-024-01204-4)
  уже рассматривает реалистичную оценку активности с учётом assay.
- Выбор измерений: [MolPAL](https://pmc.ncbi.nlm.nih.gov/articles/PMC8188596/)
  и [BioDiscoveryAgent](https://arxiv.org/abs/2405.17631). Наш trained policy
  пока не лучше frozen greedy после4запросов.
- Уверенность и остановка acquisition:
  [Inference Set Design](https://arxiv.org/abs/2410.19631) включает confidence-based
  acquisition со stopping criterion. Даже добавление abstain/stop не доказывает новизну.
- Оптимизация с ограниченным oracle budget: [PMO](https://arxiv.org/abs/2206.12411);
  [PMO-Dock](https://arxiv.org/abs/2610.19011), версия от9ноября2026,
  дополнительно рассматривает docking, specificity и перенос на новые задачи.
- Смежный2026проект [Autonomous Science Bench](https://github.com/Open-SSI/autonomous-science-bench)
  уже объединяет budgeted replay, поиск кандидатов и оценку обученной модели.
  Это пример пересечения функций, не утверждение о его широкой популярности.
- Возможное расширение RNA+малые молекулы также имеет прямых предшественников:
  [SMRTnet](https://www.nature.com/articles/s41587-025-02942-z) и
  [GerNA-Bind](https://www.nature.com/articles/s42256-025-01154-z).
  В нашем Hub эта ветка ещё не реализована.

В ряде случаев полный текст первичной статьи был недоступен через browser;
для широкого определения задачи использованы публичные заголовки/abstract
и индексированные выдержки первичных страниц. Поэтому отсутствие конкретной
функции у конкурента не выводится из этого обзора. Метрики чужих моделей
на наших данных здесь не измерялись и не сопоставлялись с их leaderboard.

## Реальная обеспеченность данными

Новая команда `python -m minimol.hub.studio coverage ASSEMBLY --out REPORT`
читает только подготовленные train/validation и считает совместно измеренные
endpoint. Отсутствие метки не превращается в inactive/negative или prediction.

Для `data/processed/studio_v1/molecular4`:

- Train: 8 826 молекул, 9 525 измеренных меток, 25 779 отсутствующих комбинаций;
  680 молекул измерены более чем в одной задаче, все четыре endpoint — у2.
- Validation: 2 165 молекул, 2 192 метки, 6 468 отсутствующих комбинаций;
  27 молекул имеют несколько endpoint, полный набор четырёх — у0.
- AMES+растворимость:620train/22validation совместных молекул. На validation
  это только8scaffold-групп — слабая база для отдельного устойчивого benchmark.
- Растворимость+липофильность:47train/5validation, всего3validation scaffold-группы.

Отдельные source-assay могут измеряться в разных условиях: общее molecule ID
не делает их одним биологически согласованным экспериментом или профилем
безопасности лекарства. Наш multitask fit остаётся корректным предсказанием
разных endpoint с масками. Но полный четырёхцелевой replay на текущем validation
получает **NO-GO по отсутствию измеренного ground truth**.

Отчёт `artifacts/studio_coverage_v1/measured_panels.json`; тестируемый код
`src/minimol/hub/coverage.py`. Существующие обученные runtime не изменены.

## Рабочая гипотеза развития

Выбирать, какое свойство какой молекулы измерить следующим, используя компактную
модель, частично раскрытую панель и ограниченный бюджет. Оценивать качество
решения о заданном assay-профиле, число запросов, ошибки принятия/отказа,
долю покрытых решений, CPU latency и память. Модель может передать сложный
случай более дорогому предиктору/измерению или отложить решение.

Это кандидат на инженерно полезную специализацию, а не доказанная новая
научная задача. Чтобы обсуждать вклад, нужно сравнить связку с существующими
acquisition/BO, transfer и uncertainty-подходами на одинаковых данных и бюджетах.
Малый размер сам по себе не доказывает превосходства: требуется измеренная
граница quality/compute и устойчивость между seed/assay.

## Источники для следующей панели

Добавлены только metadata-записи:

- `nih.tox21_panel`: [официальный Tox21 challenge](https://tripod.nih.gov/tox21/challenge/about.jsp)
  содержит12pathway assays и panel-задачи. Адаптеру потребуется различать
  original challenge, распространённые производные split и source-неоднозначности.
- `epa.toxcast_panel`: [EPA ToxCast](https://www.epa.gov/comptox-tools/exploring-toxcast-data)
  предоставляет assay-resolved bioactivity и release-specific аннотации;
  curve quality, hitcall и assay context требуют отдельного разбора.

Обе записи — `metadata_only`/`REVIEW_REQUIRED`, payload не скачан, исходные
права не проверены и не расширены. Tox21/ToxCast сами являются известными
исследованными задачами, не обоснованием новизны. Данные не означают клиническую
токсичность или безопасность; цели будущего benchmark — профили assay.
Текущий каталог `sources_v4.json` содержит36записей, прежние34сохранены.

## Последовательность следующего этапа

1. Проверить права и точный релиз, схему меток, повторные/concentration-response
   записи, структуру assay и происхождение split. Не интерпретировать unmeasured,
   inconclusive и inactive как одно значение.
2. Найти достаточно совместно измеренных2–3assay для пилота. Зафиксировать
   нетривиальное распределение профилей и минимальный объём train/evaluation
   до сравнения моделей. При дефиците — NO-GO, не заполнение ground truth прогнозами.
3. Зафиксировать общий scaffold train/calibration/validation/test protocol.
   Устранить известную cross-source val/test неоднозначность Studio v1;
   старые official single-task split сохранить отдельными benchmark.
4. Реализовать action(candidate,assay), бюджет и deferral. Доступные результаты
   replay брать только из измерений. Unit costs помечать как simulated costs,
   пока нет реальных измеренных лабораторных цен.
5. Сравнить random, frozen greedy, diversity, cost-aware uncertainty/BO и learned
   policy. Для predictor нужен сильный внешний контроль, например Chemprop,
   после проверки лицензии и в отдельном окружении. Не использовать чужую
   модель как экспериментальную истину.
6. Оценивать query-кривые, false acceptance, deferral coverage, затраты на CPU,
   bytes/параметры, новые scaffold/assay и несколько заранее заданных seed.
   Reject-all не должен выглядеть победителем: error и coverage сообщаются вместе.
7. До длинного GPU-run выполнить один фиксированный короткий CPU-пилот.
   Не заявлять SOTA/новую область/клиническую пользу из факта работы среды.

Машиночитаемая карта prior art и gates:
`configs/hub/domain_coverage_v1.json`. Этот файл задаёт следующую проверку,
а не обещает улучшение качества или исключительную научную новизну.

Проверка реализации:48тестов PASS, Ruff PASS. CLI coverage выполнен на реальной
сборке; review-only источники блокируются перед обучением. Все прежние34карточки
источников, pinned Studio recipe и runtime общей модели проверены без изменений.
Receipt: `artifacts/studio_coverage_v1/status.json`, протокол тестов рядом.
