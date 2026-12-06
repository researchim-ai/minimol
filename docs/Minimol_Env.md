# Minimol-Env: среда обучения моделей для молекул и биологии

## Назначение

Minimol становится платформой, на которой модель учится **принимать проверяемые
решения при ограниченном числе измерений**. Политикой может быть компактная сеть,
LLM с вызовом инструментов или обычный алгоритм. Среда задаёт задачу, доступную
информацию, действия, стоимость и проверяемый результат. Существующие Reg/ADMET/
RetroRank остаются полезны как предикторы, политики, компоненты наблюдения и
контрольные алгоритмы.

Первый реализованный сценарий — выбор экспериментов из уже измеренной библиотеки.
Агент видит кандидатов, запрашивает результаты нескольких измерений и выбирает
кандидата. Это retrospective replay, а не управление лабораторией и не генерация
новых экспериментальных данных.

## Что работает сейчас

- `src/minimol/environments/types.py`: строгие публичные схемы контекста,
  кандидата и действий; provenance предсказаний, единицы и тип исхода.
- `selection.py`: `reset/step`, ограничение запросов и шагов, явный отказ,
  выбор только измеренного кандидата, журнал переходов и детерминированный seed.
- `bundles.py`: публичные задания и отдельные host-only ответы, SHA256,
  сохранение исходного split. Training loader отклоняет evaluation до чтения
  закрытых ответов. Сборщики открывают только train/validation, не test.
- `adapters.py`: Gymnasium и фабрика инструментов `measure/submit/abstain`
  по контракту TRL `environment_factory`.
- `server.py`: локальный HTTP API с раздельными сессиями и лимитом их числа.
- `rollouts.py`: random и provenance-tagged predicted-greedy policies,
  переходы и необязательный behavioral SFT export.

Первый запуск: по 16 train-заданий SatMut и lipophilicity, по 16 кандидатов
и 4 запроса. Выполнены 32 эпизода / 128 раскрытых результатов. Это проверка
работоспособности, **не доказательство качества обученной модели**. Random
траектории помечены `expert_demonstration=false`; их нельзя объявлять экспертными
решениями. Новое обучение LLM/RL в рамках этой реализации не запускалось.

Источники:

- SatMut: существующие варианты с экспериментально оценённым коэффициентом
  эффекта. В наблюдении общий reference, замена и assay/cell/condition;
  коэффициент не переименовывается в непосредственную активность нового опыта.
- Lipophilicity AstraZeneca: существующий TDC cache, только uncensored `=`;
  assay и исходные единицы `tdc_native` сохраняются. Максимизация здесь служит
  упражнением для протокола выбора. Высокая липофильность сама по себе не означает
  хорошее лекарство; полноценная оптимизация потребует диапазона целевого свойства,
  ограничений ADMET и отдельно проверенного reward.

## Контракт эпизода

`reset(seed)` возвращает `(observation, info)`. Наблюдение содержит контекст,
кандидатов, опубликованные прогнозы при наличии, уже запрошенные значения,
оставшиеся бюджеты и допустимые действия. Неизвестные исходы и максимум
библиотеки в него не попадают.

Действия:

```json
{"type":"query","candidate_id":"public-id"}
{"type":"submit","candidate_id":"previously-queried-id"}
{"type":"abstain"}
```

`step` возвращает `(observation, reward, terminated, truncated, info)`.
Invalid/duplicate действия расходуют шаг и штраф, но не второе измерение.
При исчерпании бюджета среда выбирает лучший уже измеренный кандидат и выставляет
`truncated=true`; submit/abstain завершают эпизод с `terminated=true`.

Пусть `s(y)=y` для maximize и `s(y)=-y` для minimize. Суммарная награда:

```text
s(selected) - s(public_baseline) - query_cost * queries - invalid_penalties
```

Для отказа `selected=public_baseline`. Промежуточный reward отражает улучшение
лучшего наблюдаемого результата; финальная поправка убирает этот бонус при отказе
или выборе худшего кандидата. Нет нормализации скрытым oracle maximum. Для LLM,
не завершившей эпизод, callback возвращает результат отказа с уже понесёнными
затратами и дополнительным штрафом 1; незавершение не сохраняет shaping bonus.
Reward разных assay/единиц нельзя усреднять как единую биологическую метрику.

## Локальный запуск

Из корня репозитория; сборщики и rollout отказываются перезаписывать результат.
Если приведённые smoke-пути уже существуют, используйте новый каталог.

```bash
PYTHONPATH=src .venv/bin/python scripts/build_minimol_env.py \
  --source satmut --tasks 16 \
  --out data/processed/minimol_env_v1/satmut_train
PYTHONPATH=src .venv/bin/python scripts/build_minimol_env.py \
  --source lipophilicity --tasks 16 \
  --out data/processed/minimol_env_v1/lipophilicity_train
PYTHONPATH=src .venv/bin/python scripts/rollout_minimol_env.py \
  --bundle data/processed/minimol_env_v1/satmut_train \
  --out artifacts/minimol_env_v1/satmut_rollouts --export-behavior-sft
PYTHONPATH=src .venv/bin/python scripts/serve_minimol_env.py \
  --bundle data/processed/minimol_env_v1/satmut_train --port 8008
```

HTTP: `GET /schema`, `GET /tasks`, `POST /reset` с `{task_id,seed}`,
`POST /sessions/{session_id}/step` с `{action:{...}}`,
`DELETE /sessions/{session_id}`. Сервер привязан к loopback, один worker;
это custom Minimol API, **не реализация сетевого протокола OpenEnv**.

Gymnasium:

```python
from minimol.environments.bundles import load_bundle
from minimol.environments.adapters import make_gym_env

tasks, outcomes, _ = load_bundle("data/processed/minimol_env_v1/satmut_train")
task_id = next(iter(tasks))
env = make_gym_env(tasks[task_id], outcomes[task_id])
observation, info = env.reset(seed=11)
# Discrete: 0..N-1 query, N..2N-1 submit, 2N abstain.
# Observation is JSON text; numerical policies need an explicit feature encoder.
observation, reward, terminated, truncated, info = env.step(0)
```

LLM integration uses `make_trl_environment_factory(tasks,outcomes)` and
`rollout_rewards`. A compatible GRPOTrainer receives `environment_factory=factory`,
`reward_funcs=rollout_rewards`; dataset rows provide prompt, task_id and seed.
Each generation gets a separate reset/tool state. The installed **TRL 0.27.2
does not expose environment_factory**, so end-to-end GRPO is not ready in the
current dependency set. Do not silently substitute shared global tools: that
would mix parallel generation state. Upgrade/test in an isolated environment,
then prove one tiny multi-generation rollout before any real GPU training.
The adapter itself is tested independently of the trainer.

Dependencies for the current CPU path: pydantic, pyarrow; optional gymnasium,
fastapi/uvicorn for adapters. Do not alter the frozen project dependency file
as part of an unrelated run. Official interface references:
[Gymnasium Env](https://gymnasium.farama.org/api/env/) and
[TRL environment integration](https://huggingface.co/docs/trl/openenv).

## Разделение данных и доверия

`public/tasks.jsonl` можно дать политике. `private/outcomes.json` остаётся у
доверенного host. In-process Python не является sandbox: агент с произвольным
выполнением Python или доступом к этим файлам прочитает ответы. Для недоверенной
политики нужны отдельный процесс/контейнер, только публичный mount, инструментальный
API без shell и управление reset со стороны evaluator. HTTP сам по себе такой
изоляции не создаёт. SHA256 проверяет целостность, не подлинность источника.

Бюджет действует на эпизод; evaluator должен ограничивать число reset и не давать
повторно запоминать тот же held-out pool. Опубликованные ранее наборы могут
встречаться в pretraining LLM: их нельзя объявлять гарантированно закрытыми.
Финальный benchmark должен иметь зафиксированные split/grouping/бюджет до запуска.

Никакие новые исходные данные не скачаны. Cache/rollout остаются в ignored
каталогах, source SHA и `LOCAL_USE` сохраняются; упаковка среды не расширяет права
на исходные данные и веса. Публичный релиз каждого источника требует его review.
Predicted/synthetic rewards всегда маркируются отдельно от experimental outcomes.

## Исполняемый план развития

1. **Текущий v1 — завершить foundation.** Проверить ядро, Gym, HTTP, split firewall,
   reward accounting и реальные train rollouts. Сохранить status/manifest и команды.
2. **Зафиксировать первый learning benchmark.** Отдельно SatMut и molecular endpoint;
   train/validation без пересечения исходных biological/scaffold groups где возможно.
   Validation не выдаёт policy обновления весов. Сначала random, fixed prediction,
   supervised ranker и простая acquisition policy; одинаковые pools/query budgets.
   Метрики: selected value, regret к host-only pool oracle, query curve, invalid rate,
   abstention, cost, latency и bootstrap по независимым группам, а не по шагам.
   Эти новые evaluator/encoder/normalization ещё нужно реализовать; v1 их не заявляет.
3. **Первый обученный агент.** Проверить совместимый TRL в отдельной среде,
   подобрать компактную tool-capable LLM по локальным ресурсам и лицензии;
   behavioral SFT только для схемы, затем reward training. Сравнить с compact
   non-LLM ranker. Условия допуска: корректные tool calls, отсутствие label leak,
   перенос на новые группы, выигрыш над random/predictor при равном бюджете.
   Сначала CPU/preflight и короткий GPU0 pilot с зафиксированным walltime; никаких
   автоматических многочасовых обучений или поиска по test.
4. **Surrogate-backed design.** Подключить наши Reg/ADMET как явно помеченные
   predictors. Добавить допустимые edits/chemical constraints, uncertainty и
   out-of-domain guard; нельзя выдавать оптимизацию предиктора за experimental win.
   Нужен независимый измеренный panel против reward hacking.
5. **Retro environment.** Использовать существующий RetroRank и RetroEnv audit;
   сначала завершить license/private-route visibility gates. Reward вычисляет
   отдельный reaction/route verifier с chemistry constraints и стоимостью маршрута.
   Совпадение с одной reference route само по себе не доказывает решение.
6. **Расширение задач.** RNA/protein/многокритериальный ADMET добавлять отдельными
   backend/verifier после source/split/rights checks. Общие schemas, tool protocol,
   transitions и evaluator reuse; научные rewards зависят от конкретной задачи.

Успех платформы: разные политики воспроизводимо учатся и сравниваются на нескольких
задачах с проверяемым исходом. Успех конкретной модели измеряется отдельно; работающий
environment и победа ДНК-ансамбля по MAE не означают готовую универсальную bio-LLM.
