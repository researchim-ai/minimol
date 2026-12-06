# Molecular Studio: общая модель и обученный выбор измерений

Реализован и выполнен первый цикл студии: подготовка нескольких молекулярных
задач, обучение общего encoder с отдельными головами, честное сравнение с
отдельными сетями и обучение policy выбора экспериментов. Это CLI-конвейер;
графический интерфейс, генерация молекул и обучение LLM в этот этап не входят.

Общая модель содержит **296 580 параметров** и обслуживает четыре endpoint.
Policy содержит **289 дополнительных параметров**, использует замороженную
общую модель и результаты уже запрошенных измерений. Полная система поэтому
не является самостоятельной молекулярной моделью на 289 параметров.

Все результаты ниже — development, seed11. Права исходников данных сохраняют
статус LOCAL_USE. Данные/веса находятся в ignored cache, публикация не выполнена.
Старые AMES/RNA/Reg-модели и их рецепты сохранены.

## Данные и защита от утечек

Используются существующие reviewed TDC caches: AMES, hERG, AqSolDB solubility,
AstraZeneca lipophilicity. Свежая загрузка/актуализация TDC не заявляется.

После task-specific QC и карантина конфликтов действует общий firewall:
из train каждого endpoint исключаются молекулы и scaffolds, встречающиеся
в validation/test любого из четырёх источников. Поэтому общая модель не может
увидеть validation-молекулу одной задачи через train другой. Для ациклических
структур scaffold fallback — точная идентичность; универсального отделения
близких молекул нет. Validation после QC сохраняется; исходные test-значения
во время обучения не читаются. Ingestion видит исходные метки для QC.

Получены следующие размеры:

- AMES: 2 848 train / 726 validation, 218 validation scaffold-групп.
- hERG: 316 / 63, 40 групп.
- Растворимость: 3 855 / 983, 439 групп.
- Липофильность: 2 506 / 420, 205 групп.

Общий дополнительный карантин: 3 376 train-наблюдений.
Обучение использует 9 525 меток для 8 826 уникальных молекул; из 35 304
возможных молекула×задача комбинаций большинство не измерено. Отсутствующая
метка маскируется, а не превращается в ноль. Конфликтующие измерения не усредняются.

Новый AMES train меньше прежнего (2 848 вместо 5 076), поэтому сравнение
с прошлой AMES-моделью не изолирует эффект архитектуры. Контроли этого запуска
получают ровно тот же новый train/validation.

Дополнительный аудит выявил пересечения validation одной задачи с test другой:
например, 54 validation-молекулы растворимости встречаются в AMES test.
Общий train-firewall не решает независимость между разными evaluation-разделами.
Тестовые результаты здесь не заявляются; перед будущим multitask test нужен
отдельный согласованный протокол разбиения. Числа пересечений, без test-метрик:
`artifacts/studio_v1/cross_endpoint_evaluation_overlap.json`.

Сборка: `data/processed/studio_v1/molecular4`. Manifest фиксирует payload SHA256,
источники, версии, units, audit и код подготовки. Test не материализован.

## Модель и сравнение

Вход Morgan radius2 / 1024 bits. Общий encoder:
1024→256→128 с LayerNorm, SiLU, dropout0.2; четыре независимых выхода.
Binary-головы обучаются BCEWithLogits, регрессионные — MSE после стандартизации
по своему train. Масштабы и единицы не смешиваются; inference возвращает
native endpoint value либо некалиброванную вероятность.

Фиксированный AdamW lr0.001/wd0.01, batch256, CPU2threads, максимум30эпох
и60сек на fit. Ранняя остановка patience6 после минимум10эпох. Общий checkpoint
выбран по среднему validation-loss голов; лучшая эпоха3 из10полных.
Контроли: четыре отдельные сети с тем же encoder и по одному выходу
(296 193 параметра каждая), фиксированные LogReg/Ridge, train-константы.
Суммарно четыре независимые сети содержат 1 184 772 параметра.

Результаты общей / отдельной сети / линейного контроля:

- AMES AUROC: **0.85684 / 0.84788 / 0.77030**.
- hERG AUROC: **0.85771 / 0.77128 / 0.79654**.
- Растворимость MAE: **1.29460 / 1.28232 / 1.66485**.
- Липофильность MAE: **0.69429 / 0.67277 / 0.80475**.

Общая модель точечно лучше отдельных сетей на binary-задачах, немного хуже
на MAE регрессий. Она лучше линейных контролей по указанным основным метрикам.
Описательные парные scaffold-bootstrap интервалы отличий общей от отдельных
сетей пересекают ноль у всех четырёх задач; устойчивое преимущество не доказано.
Нет подбора конфигураций или автоматической замены прежних моделей.

Отчёт, все checkpoints и прогнозы:
`artifacts/studio_v1/molecular4_checked/report.json`.
Парные интервалы: `artifacts/studio_v1/multitask_comparison.json`.
Сохранённые модели проверены повторной загрузкой, включая четыре single-task
checkpoint. Runtime проверяет SHA256 модели и feature/trainer-кода.

Первый технический запуск `artifacts/studio_v1/molecular4` завершил обучение,
но не сериализовал отчёт: постоянный прогноз константного baseline дал NaN
Spearman. Исправлено на null; тот же рецепт повторён в новом каталоге.
Это не дополнительная конфигурация или независимый seed. Старые файлы сохранены.

## Первый обученный acquisition-agent

Задача: выбрать четыре измерения из16кандидатов, затем получить лучший
из измеренных результатов растворимости. Это retrospective replay измеренной
библиотеки, не выполнение новых лабораторных опытов. Максимизация данного
свойства не означает оптимальное лекарство.

Агент видит замороженный прогноз, fingerprint-сходство и только уже раскрытые
исходы. Его признаки: прогноз в train-нормированных единицах, поправка по
наблюдённым residual, максимальный Tanimoto, результат ближайшего измеренного
кандидата, средний наблюдаемый исход, доля потраченного бюджета и плотность fp.
Ни скрытые значения остальных кандидатов, ни pool oracle в policy не передаются.

REINFORCE + EMA baseline0.95, Adam lr0.001, gradient clip1; фиксированные600
train-эпизодов при бюджете60сек. Encoder заморожен; validation не обновляет
ни policy, ни encoder. Запуск завершил все600эпизодов. Learned policy
адаптирует следующие запросы к наблюдениям, но не учит abstain/раннюю остановку:
в этом benchmark все алгоритмы используют ровно четыре запроса.

Для evaluation по hash выбирается один представитель scaffold, без просмотра
его значения. Построено27непересекающихся пулов по16кандидатов:432scaffold,
ещё7не образовали полный пул. Контроли — random с20повторами, greedy по
замороженному прогнозу и фиксированная эвристика разнообразия.

Средний regret к host-only oracle пула; меньше лучше:

- Random: **1.29750**.
- Greedy: **0.05927**.
- Diversity: **0.03767**.
- Обученная policy: **0.05927**.

Policy намного лучше random, но по итоговому выбору совпала с greedy.
Её выигрыш над greedy не получен; точечно лучше diversity-эвристика.
Улучшение над random в основном уже обеспечивает молекулярный predictor.
Сохранены query-кривые1..4, reward с query_cost0.01, latency и парные интервалы
по независимым scaffold-disjoint пулам. Latency исключает общий предварительный
расчёт predictor. Интервалы условны на одном seed и fitted predictor.
Сам predictor выбран на этом development; это не независимая оценка агента.

`artifacts/studio_v1/acquisition_solubility/report.json` содержит сводку;
`policy.pt` — веса, `training.json` — историю и четыре train-rollout примера
с `expert_demonstration=false`, `episodes.json` — evaluation.
Публичные задания и приватные исходы разнесены в validation_pools;
loader обучения отклоняет этот validation bundle до чтения приватных ответов.
Повторный evaluation принимает только зафиксированный checksum bundle.
Python host остаётся доверенным, это не sandbox для произвольного чужого кода.

## Повторение и использование

Зависимости уже используются проектом: PyTorch, RDKit, pandas/PyArrow,
scikit-learn/SciPy. После установки пакета доступен `minimol-studio`;
без переустановки используйте модуль из корня проекта:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub.studio build \
  --recipe configs/hub/studio/assembly_v1.json --out data/processed/studio_rebuild
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m minimol.hub.studio train data/processed/studio_rebuild \
  --out artifacts/studio_rebuild/model --epochs 30 --seconds-per-fit 60
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m minimol.hub.studio policy data/processed/studio_rebuild \
  --predictor artifacts/studio_rebuild/model --out artifacts/studio_rebuild/policy \
  --episodes 600 --seconds 60
```

`build --sources ID1 ID2 ...` поддерживает2..8reviewed локальных TDC endpoint.
Если исходных кешей нет, сначала нужен их прежний загрузчик/проверенный импорт;
клонирование Git не скачивает их автоматически. Выходы не перезаписываются.

`predict RUN --input INPUT.jsonl --out artifacts/NEW.json` принимает записи
`{"smiles":"CCO","source_id":"tdc.ames"}` или другой известный source_id.
Неизвестные endpoint/assay отклоняются.

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 .venv/bin/python -m minimol.hub.studio evaluate-policy \
  artifacts/studio_v1/acquisition_solubility \
  --predictor artifacts/studio_v1/molecular4_checked \
  --bundle artifacts/studio_v1/acquisition_solubility/validation_pools \
  --out artifacts/studio_policy_replay_new.json
```

Протокол до запуска: `configs/hub/studio/pilot_v1.json`; фактический успешный
model-out после исправления сериализации — molecular4_checked, остальные
гиперпараметры те же. Актуальный registry `model_series_v4.json`:18записей,
включая плановые. Итоговая проверка и hashes: `artifacts/studio_v1/status.json`.

## Что развивать дальше

1. Проверить устойчивость модели на нескольких фиксированных seed; для
   регрессий изучить отдельные adapters/heads вместо обещания единого победителя.
2. Согласовать совместное validation/test-разбиение до test-заявлений;
   сохранить отдельные старые single-task benchmark для сравнения с работами.
3. Для policy проверить эффект адаптации на фиксированных query-кривых и
   дополнительных endpoint. Не тратить длинный RL-run, пока не видно
   преимущества перед frozen greedy/diversity при том же бюджете.
4. Отдельно добавить целевые диапазоны/ограничения нескольких свойств, обучение
   stop/abstain и стоимость измерений. Текущий reward и policy этого не моделируют.
5. RNA-CNN, генерация кандидатов, белки и LLM-инструментальный агент остаются
   самостоятельными следующими конвейерами, а не уже готовыми результатами.

Проверки: **45 тестов PASS**, Ruff PASS. Пересборка по переносимому
`configs/hub/studio/assembly_v1.json` дала тот же assembly identity и hashes.
Проверены реальные CLI prediction/replay, reload всех четырёх single-task
checkpoint, сохранность старых AMES/RNA runtime и все новые artifact SHA256.
Рецепт содержит только метаданные/хеши, без молекул и меток. Известное
предупреждение Starlette/httpx из HTTP-тестов не влияет на результат.
