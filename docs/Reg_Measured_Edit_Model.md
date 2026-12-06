# Minimol Edit: измеренные эффекты замен и выбор кандидатов

Реализованный этап после full-author Gosai и lentiMPRA. Гипотеза: компактный
encoder с локальной картой эффектов замен может выбирать полезные мутации
дешевле повторного расчёта всех мутантов. Превосходство пока не установлено.

## Данные и права

Kircher et al., Nature Communications 10:3583 (2019),
https://doi.org/10.1038/s41467-019-11526-w ; официальный портал
https://kircherlab.bihealth.org/satMutMPRA/ . Портал разрешает использование
опубликованных данных с цитированием. Статья CC-BY4; лицензию статьи не следует
автоматически переносить на любой файл репозитория. В реестре данных источник
оставлен LOCAL_USE, коммерческое использование и перераспространение не заявлены.
GPL3 Shiny-приложение не импортируется, не копируется и не исполняется.

Таблицы elements/promoters/enhancers зафиксированы по Git-ревизии
5c82406a372370e709813b6ccc66d5ac6a232d5e, размеру, Git blob SHA1 и SHA256.
Файлы, восстановленные последовательности, веса и результаты остаются в ignored
`data/` и `artifacts/`; загруженные данные не включать в git.

В двух сборках генома представлены одни наблюдения: GRCh37 и GRCh38 нельзя
считать удвоением датасета. Для исходного контекста выбран hg19; UCSC API
предоставил 21 геномный контекст, 9843 основания, 0 несовпадений REF.
Это геномная последовательность, а не подтверждённая полная плазмидная конструкция.
Длины 187–601 bp сохраняются целиком; не обрезаются до 200 bp.

Primary benchmark: 21 условие из 29; альтернативные условия/реплики/flip не
используются как независимые элементы. Названия исходной таблицы сохраняются,
включая GP1BA. Только однонуклеотидные замены A/C/G/T, Barcodes≥10,
конечный Coefficient и pValue∈[0,1]. Получено 28932 эффекта:
22270 train (15 семейств), 2360 validation (3), 4302 test (3).
Отфильтровано 4302 из 33234 primary строк. Label — экспериментально оценённый
коэффициент log2 эффекта из регрессионной модели мутагенезной библиотеки;
это не отдельные сырые активности изолированных пар WT/ALT.

Зафиксированный split: validation LDLR/HNF4A/HBB; test SORT1/MSMB/HBG1;
остальные train. Каждое семейство полностью в одном разделе; каждый отложенный
клеточный контекст имеет поддержку в train. Это элементный holdout, не
доказательство полной независимости по гомологии или независимого нового study.
Activity replay: 310153 train-строки lentiMPRA, после исключения 16 строк,
пересекающих отложенные SatMut-локусы GRCh38 с защитой ±200 bp.

## Модели и обучение

`EditRegressor`, общий Gated encoder 144 канала, 6 блоков, positional pooling.
12 контекстов клетка/условие и отдельные 3 activity-контекста. Вариант `map`:
909792 параметра; `paired`:904544. Карта использует локальные признаки,
глобальный readout, embedding контекста и альтернативного основания. Предсказывает
эффект и остаточный масштаб для всех замен одним проходом encoder. Тождественная
замена имеет строго нулевой эффект. Это приближение обученной картой, не exact ISM.
`paired` оценивает разность потенциалов исходной и мутантной последовательностей
с батчированием мутантов по128. Условия, метки, начальные encoder-признаки,
последовательность выборок и loss совпадают. При early stopping фактическое число
эпох может различаться и явно сохраняется.

Обе модели получают feature-only Basset prior из
`artifacts/reg_gated_features_v1/pretrain/encoder.pt`; MPRA-дообученные Gosai/lenti
encoder не используются: они могли видеть активность отложенных SatMut-локусов.
Наличие этих локусов в DNase/pretraining экспозиции Basset полностью не исключено.
Task heads свежие. Нормализация delta — только train RMS по контексту без вычитания
среднего, activity — train mean/std. Исходные assay шкалы не смешиваются.

Seed11, AdamW3e-4/weight_decay.01, cosine80epochs, patience15,32steps/epoch;
каждый шаг: один parent, до64 его измеренных SNV,32 сбалансированных activity rows.
Loss=Huber(delta)+.1 GaussianNLL+.1 pairwise ranking+.25 activity Huber.
Checkpoint выбирается по macro MAE трёх validation elements. Test не используется
для выбора эпохи/гиперпараметров. Profile5epochs продолжает тот же80epoch schedule
с optimizer/RNG/sampler state, без перезапуска. Это небольшой ограниченный pilot,
не гарантированно оптимальный рецепт и не окончательный релиз.

## Проверка пользы

MAE по вариантам и macro по элементам, zero-effect diagnostic, направление сильных
эффектов, эмпирическое покрытие интервалов и риск при удержании100/80/50% вариантов.
Калибровка только validation: global/context quantile |residual|/scale. Три
validation элемента и выбор checkpoint по ним не дают гарантии покрытия; масштаб
остатка не равен эпистемической уверенности.

Panels Top1/5/10/20: предсказанный эффект и нижняя граница; measured effect,
hit rate (Coefficient≥.25,p≤.05), oracle regret и ожидание uniform random.
Selector получает только идентификаторы и модельные оценки. Replay greedy/random/
adaptive UCB имеет20 уникальных запросов, раскрывает только выбранные исходы;
это ретроспективная библиотека, не новое лабораторное измерение. Off-target
selectivity не измерена в этом источнике и не выдаётся за подтверждённую.

Итог `comparison.json` проверяет совпадение variant IDs, истинных эффектов,
normalization/prior/data/schedule. MAE bootstrap — по родительским семействам,
не по десяткам тысяч зависимых мутаций. Три test-family и один seed недостаточны
для громкого superiority. Один замер latency без прогрева — диагностический;
сравнение с fastISM и сильными опубликованными вариантными моделями ещё нужно.

## Исполнение

Подготовлено и проверено локально; запуск GPU0 последовательно после
`artifacts/lentimpra_context_v1`, не параллельно. Новая очередь:
`artifacts/satmut_edits_v1/status.json`. Наследует фактический остаток R2 после
предшественника, без нового бюджета; profiles≤300s каждый, paired fit≤1800s,
map fit≤900s. Admission использует измеренный runtime с запасом1.3; при нехватке
времени сохраняет NO_GO. Снимки исходников и receipts проверяются; GPU1 не занят.

```bash
PYTHONPATH=src .venv/bin/python scripts/fetch_lentimpra.py --config configs/data/satmut_kircher2019.json --out data/raw/satmut_kircher2019
PYTHONPATH=src .venv/bin/python scripts/fetch_satmut_references.py
PYTHONPATH=src .venv/bin/python scripts/prepare_satmut.py
# Подготовленные каталоги не перезаписываются. Не дублировать работающую очередь.
PYTHONPATH=src .venv/bin/python scripts/follow_reg_edits.py
# После готового checkpoint: явно предсказанные, НЕ измеренные SNV.
PYTHONPATH=src .venv/bin/python scripts/predict_reg_edits.py --checkpoint artifacts/satmut_edits_v1/map/checkpoint_best.pt --sequence ACGTACGTACGT --context 'HepG2|standard' --out artifacts/edit_proposals.json
```

Для релиза дальше: несколько заранее фиксированных seeds и новые held elements,
отдельный study/assay transfer, сильный опубликованный variant-effect comparator
с одинаковым доступным контекстом и cost; экспериментальная проверка выбранных
новых последовательностей. Суммировать одиночные эффекты для multi-edit без
проверки взаимодействий нельзя. Протокол few-shot требует support/query разделения
до обучения/выбора checkpoint; текущая residual calibration не является таким тестом.
