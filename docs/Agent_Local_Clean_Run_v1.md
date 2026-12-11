# Агентский сценарий в чистой среде: локальный прогон

11 декабря 2026. **14/14 заданий**, 49.41 секунды на участническую попытку
при бюджете 1800 секунд. Подготовка окружения и операторского эталона в это
время не входят. Participant kind: **local_agent**, independent=false.

Текущий агент в чате выбрал команды и подготовил ответы по публичным заданиям.
Его файловая система не была изолирована от checkout и код grader был доступен;
это не слепое тестирование и не независимая оценка стороннего агента. Отдельный
субагент или внешний провайдер не запускался. Нельзя выдавать этот результат за
сравнение моделей агентов, SOTA, биологическое обобщение или измерение стоимости.
Token/cost receipts отсутствуют; соответствующие поля остаются null.

## Что фактически выполнено

- Шесть native RNA inference: Sugimoto MRL и human/mouse stability PC1,
  каждый single seed11 и фиксированный mean трёх seeds. Порядок записей,
  единицы, метаданные и численные результаты проверены grader.
- Два контракта прочитаны без десериализации tensors, с запрещённым импортом Torch.
- Разобраны отрицательный MRL transfer, неоднозначный mouse secondary interval,
  недопустимость выдумывания splice annotations и подмены PC1 на часы.
- Найден CYP development CSV, проверен его SHA, сохранены TRAIN/VAL роли и notices.
- Реально обучены constant/logistic/ExtraTrees controls на **535 строках**
  (**387 TRAIN /148 VAL**), без тестовой оценки и HPO.
- Отдельный reproduction-run повторил параметры, split, preprocessing,
  predictions и model arrays; report ссылается на SHA исходного run.

Восемь inference/train/reproduce команд имеют сохранённые command/cwd/time,
stdout/stderr и SHA логов. Это локальные операторские execution receipts,
не аутентифицированный провайдером transcript. Ответы по evidence записал
сам агент; автоматический scripted-smoke runner не использовался.

Операторский эталон обучения создан **до начала попытки** тем же установленным
runtime в том же чистом окружении. Это отдельный reference-fit, не участническое
обучение. Старые эталоны не перезаписывались, численные требования grader не
ослаблялись. В публичный pack добавлен `runtime-environment.json`: версии пяти
training dependencies, source SHA lab, reference SHA и полный dependency-lock SHA.
Оригинальная schema ключа и 14 заданий сохранены.

Чистое окружение восстановлено офлайн по уже проверенным **35 wheels**, Python3.12,
LinuxCPU. Важный практический вывод: exact reproduction benchmark необходимо
привязывать к runtime/dependencies — несовпадающая среда не должна маскироваться
под неспособность агента выполнить обучение.

Negative control с намеренно неправильными единицами одного MRL-ответа получил
**13/14**, соответствующее задание отклонено. Это отдельный scripted контроль,
не ещё одна агентская попытка. 38 unit tests прошли, включая локальную атрибуцию,
защиту grader и существующие RNA/CSV/Alpha workflows.

## Повторение подготовки и оценки

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_agent_clean_benchmark_v1.py \
  --python /absolute/path/to/clean-env/bin/python --out artifacts/new-agent-pack

PYTHONPATH=src .venv/bin/python -m minimol.agent_benchmark start \
  --workspace artifacts/new-agent-pack/challenge/workspace \
  --evaluator artifacts/new-agent-pack/challenge/evaluator \
  --out artifacts/new-agent-attempt --label local-participant --kind local_agent
```

Агенту выдаются `workspace`, установленный native runtime/документация и
отдельный submissions. Оператор сохраняет evaluator и reference вне доступных
агенту mounts. **Такое ограничение не обеспечивается самим prepare/start**:
для независимого результата нужен внешний runner с реальным filesystem/container
ограничением и зарегистрированными моделью, настройками, transcript и budget.
`external_agent` — декларация оператора, не доказательство независимости.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.agent_benchmark grade \
  --workspace artifacts/new-agent-pack/challenge/workspace \
  --evaluator artifacts/new-agent-pack/challenge/evaluator \
  --submissions artifacts/new-agent-attempt --out artifacts/new-agent-score.json
```

`scripts/record_agent_command_v1.py` сохраняет отдельные local-agent CLI receipts,
не решает задания и не читает ключ. Для передачи публичных файлов:

```bash
PYTHONPATH=src .venv/bin/python scripts/export_agent_benchmark_v1.py \
  --workspace artifacts/new-agent-pack/challenge/workspace \
  --evaluator artifacts/new-agent-pack/challenge/evaluator \
  --out artifacts/new-public-workspace.tar.gz
```

Экспорт текущего pack проверен: **34 файла /689118 байт**, без evaluator,
операторского reference и submissions. Архив содержит разрешённые TRAIN/VAL
данные/inputs и собственные веса с исходными notices; это локальный артефакт,
в Git не добавляется. Полная исходная работа не является приватным benchmark,
публичность моделей/примеров исключает утверждение contamination-free.

## Артефакты и границы результата

`artifacts/agent_local_clean_v1/` содержит `preparation.json`, `score.json`,
`negative-score.json`, `submissions/commands`, `participant-disclosure.json`
в submissions, публичный archive и `execution_report.json`.
Новые benchmark-код/утилиты идут после ранее замороженного wheel: тот wheel
используется для native inference/train, оператор использует текущий benchmark
из source. Старый wheel/релизы и научные source pins не изменены.

Следующее: независимый supervised агентский прогон на ограниченных mounts;
отдельно итоговая готовность моделей к релизу по их конкретным endpoint.
Этот результат подтверждает исполнимый сценарий лаборатории, а не превосходство
биомоделей. Новых datasets, raw TEST queries, обучения нейросетей серии или
публичных загрузок нет. Оба stability TEST остаются использованными.
