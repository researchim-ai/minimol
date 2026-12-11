# Стабильность белков: TRAIN-CV, первый TEST и локальный кандидат

Продолжение [development-экспериментов](Protein_Stability_Candidates_v1.md).
Получен небольшой собственный исследовательский кандидат, проверенный на ранее
зарезервированных белках. Его преимущество зависит от метрики и baseline;
превосходства над всеми моделями нет. Данные этого TEST теперь использованы.

## TRAIN-only проверка до TEST

`configs/research/stability_cv_v1.json`: пять folds по reference-компонентам
внутри прежних40 TRAIN-белков/69,969вариантов. Компоненты одного UniProt или
с edit-similarity>=0.5 не пересекают роли. Все64 исходных reference образовывали
отдельные компоненты под этим порогом: remote homology не исключена.
Прежние12 validation и12 TEST не входят в обучение/оценку этих folds.

В каждом fold заново обучены Ridge и три additive-сети,1000updates/batch2048.
Всего15 neural fits и5 Ridge fits. Масштаб targets и assay weights рассчитаны
только на fold-TRAIN. Ни один полный TRAIN checkpoint/Ridge не переиспользован
для предсказания исключённых из fold белков.

Предложенный ранее router не изменён: одиночная замена → среднее трёх сетей;
двойная → Ridge. Out-of-fold protein-macro результаты:

- Ridge: MAE **0.711217**, Spearman **0.551878**.
- Router: MAE **0.694345**, Spearman **0.547502**.
- MAE router ниже на всех **5/5 folds**, в среднем примерно на2.37%.

Корреляция немного ниже Ridge, в пределах заранее заданного допуска0.01.
Зафиксированный критерий пройден. Это developmental robustness check уже
предложенного правила, не независимое исследование; обучающие части folds
пересекаются. Все20 checkpoints/численных контролей и метрики независимо
воспроизведены, максимальное CPU/GPU расхождение9.54e-7.

## Одна оценка зарезервированного TEST

Протокол `configs/research/stability_holdout_v1.json` записан до обращения
к численным TEST-меткам. Использованы **существующие full-TRAIN веса**, без
дообучения после CV. До запроса `DMS_score` сохранены все пять массивов
предсказаний на23,067вариантах12 зарезервированных белков и их hash proof.
Входные последовательности реконструированы и сверены с прежними hash.
Исходные таблицы: `configs/data/protein_stability_v1.json`.

Protein-macro MAE / Spearman на TEST:

- **Router95,837params: 0.820593 /0.614232**.
- Ridge: **0.831518 /0.599581**.
- ExtraTrees: **0.807399 /0.575705**.
- Прежнее среднее трёх MLP256,131params: **0.913235 /0.570381**.
- Прежний фиксированный MLP seed11,85,377params: **0.922168 /0.562228**.

Router улучшает MAE Ridge примерно на **1.31%**, выигрывает MAE на8/12белков
и Spearman на9/12. Прежнее neural mean хуже router по MAE примерно на10.14%
от его собственной ошибки, а router использует в2.67раза меньше параметров.
Это полезное сравнение с нашими прежними сетями, не лидерство во всей области.
ExtraTrees имеет лучшую MAE; у router выше корреляция. Обе метрики публикуются.

Зафиксированный наблюдаемый TEST-критерий пройден. Но описательный paired-protein
bootstrap интервал разности MAE router−Ridge равен **[−0.02643,0.00299]** и
включает ноль: уверенного статистического превосходства над Ridge не установлено.
Против прежнего neural mean интервал [−0.16769,−0.02561]. Bootstrap20,000draws,
seed20261208; это не formal noninferiority test и не доказательство переноса
между семействами/лабораториями.

Когорта того же исследования Tsuboyama2023, подмножество ProteinGym. Это не
официальная оценка всего MegaScale или независимый эксперимент. Прямые источники,
исходный CC-BY-4.0 и MIT processed distribution записаны в
`LICENSES/Protein_Stability_v1.md`; собственные допустимые веса — Apache-2.0.

Независимо пересчитаны все5методов и12белков из кэшированных targets, без
повторного запроса исходных меток. Native replay128вариантов совпал точно.
Повторная оценка тем же CLI запрещена эксклюзивным `assessment_started.json`:
даже прерванная попытка не должна молча превращаться в новый слепой TEST.

## Локальный пакет

`artifacts/stability_evaluated_v1/package`, архив
`artifacts/stability_evaluated_v1/minimol-stability-router-96k-research-v1.tar.gz`.
Статус: **LOCAL_EVALUATED_RESEARCH_CANDIDATE**, без публичной загрузки или
автоматического включения в default own-series. Нового обучения при упаковке нет.

95,837parameters =3×31,745 neural +602 общего Ridge, не одна31kсеть. Для single
выполняются95,235 neural parameters, для double602 linear; WT → архитектурный0.
Веса не менялись после предсказания TEST. Пакет добавляет отдельные quality и
verification receipts. Старый внутренний bundle сохраняет creation-time поле
`test_assessed:false`; новый evaluated API возвращает актуальное
`test_assessed:true` и ссылку-хеш на зафиксированную оценку.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.stability_evaluated predict \
  --package artifacts/stability_evaluated_v1/package \
  --input artifacts/protein_stability_v1/example_input.json \
  --out /tmp/minimol-stability-evaluated.json
```

Вход: `id/reference/variant`,37–72канонических аминокислот, максимум2замены.
Выход: ProteinGym processed ddG_ML_float score, higher is more stable. Это не
установленная калибровка kcal/mol, in-vivo стабильность или патогенность.
Seed disagreement не является калиброванной неопределённостью. Проверены
целостность пакета и точное воспроизведение после распаковки архива с текущими
зависимостями; установка зависимостей на чистую машину не проверена.

## События исполнения и следующие действия

В scientific manifest оценки попал ещё пустой stdout-файл, после чего процесс
дописал итоговый JSON. Единственное расхождение было в этом логе. Исходный manifest
сохранён; отдельный finalizer подтвердил точное совпадение stdout с сохранённой
оценкой и записал `manifest_finalized.json`. Веса, прогнозы и targets не менялись,
обучение/оценка и чтение исходных меток не повторялись. Полная история сохранена.

Артефакты: `artifacts/stability_cv_v1/verification.json`,
`artifacts/stability_holdout_v1/{assessment,verification,execution_report}.json`,
`artifacts/stability_evaluated_v1/package_receipt.json`.

**Эти12 TEST-белков теперь consumed.** Не выбирать на них новые архитектуры,
гиперпараметры, ансамбли или маршруты и не называть повторную оценку свежим test.
Дальше: интеграция кандидата в agent-facing каталог с его ограничениями,
проверка установки в отдельной среде и расширение измеренных белков с аудитом
пересечений. Новому научному сравнению нужен новый зафиксированный holdout;
больше вариантов тех же белков не заменяют разнообразие белковых контекстов.
