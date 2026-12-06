# Структура репозитория и защита публикации

Проверено 3 декабря2026. Корень проекта содержит код, конфигурации, документацию
и атрибуцию. Experimental payloads и локальное состояние остаются вне Git.

## Где искать актуальное

- `README.md` — обзор возможностей и последние результаты.
- `AGENT_TASK.md` — вход для агента, актуальный статус в начале; ниже длинная
  историческая очередь. История сохранена, не считается списком активных задач.
- `docs/Research_Environment_Plan.md` — основной план среды bio/molecule research.
- `configs/research/bio_next_stage_v2.json` — текущая машинная очередь работ.
- `src/minimol/` — библиотеки, training/evaluation и agent-facing tools.
- `scripts/` — воспроизводимые CLI, эксперименты и вспомогательные проверки.
- `tests/` — тесты кода и контрактов; fixtures создаются локально тестами.
- `configs/` — небольшие версии source/task/model manifests и recipes.
- `LICENSES/` — source-specific reviews и `data_registry.csv`, не датасеты.
- `docs/` — планы, результаты, ограничения и история исследований.

Versioned численные runtime нельзя массово переименовывать/форматировать ради
косметической уборки: их SHA входят в сохранённые модели и результаты.
Старые research scripts/docs остаются воспроизводимой историей. Это не означает,
что все направления активны, все catalog entries training-ready или все модели
включены в source checkout. Модельный registry ссылается на локальные artifacts;
после чистого clone часть weights/evidence будет отсутствовать до восстановления.

## Что остаётся локально

`data/`, `artifacts/`, `results/`, `models/`, checkpoints, training logs и caches
исключены `.gitignore`. Около5ГБ данных и14ГБ артефактов на момент проверки
не отслеживались Git. Имена/checksums/URL в source manifests — воспроизводимая
метаинформация; referenced payload не становится Git content из-за наличия пути.

Дополнительно исключены private cloud/SSH/agent directories, `.env.*`, ключи,
локальные sessions/SQLite, архивы, dataset dumps и типовые веса всех направлений.
`.env.example/.sample/.template` допустимы только с placeholders; содержимое
всё равно проверяется. Из CSV разрешён только source license registry.
Docs PNG/SVG assets оставлены как небольшие иллюстрации результатов.

Ни чужие notebooks из ignored source_review, ни datasets/checkpoints не нужно
переносить в source tree. Public source license не даёт автоматически права
публиковать training data или weights. Конкретные условия остаются в `LICENSES/`.
Этот guard не заменяет проверку прав и не доказывает legal compliance.

## Проверка перед коммитом

```bash
make git-hygiene
make git-hygiene-history
```

`scripts/check_repository_hygiene.py` не требует зависимостей кроме Python/Git.
Первая команда проверяет реальные **blobs индекса**, текущие tracked файлы и
untracked candidates, которые не ignored. Поэтому уже staged secret обнаружится,
даже если рабочая копия после этого была очищена, и `git add -f` не обходит guard.
Вторая дополнительно проверяет деревья всех достижимых локальных refs/commits.
Скрипт ничего не stage/commit/push, не удаляет файлы и не отправляет их в сеть.
Результат — JSON и exitcode0/1; ошибки аудита дают2, а не ложный PASS.

Блокируются generated/private paths, symlink/submodule candidates, файлы>5MiB
и высокодостоверные шаблоны private keys, GitHub/HF/OpenAI/AWS/Slack credentials.
Значения секретов не выводятся; token-shaped filenames также редактируются.
Это heuristic scan: произвольный пароль, неизвестный формат credential или
remote-only/unreachable history могут не обнаружиться. Проверена локальная
копия Git, не содержимое всех объектов GitHub или внешних backups.

CI выполняет `--tracked-only` до установки пакетов и тестов. Он проверяет
содержимое будущего checkout, а не все старые commits; history audit запускается
явно. Тесты guard проверяют index-vs-worktree, force-add, deleted-secret history,
real ignore rules, size/symlink boundaries и отсутствие секретов в диагностике.

## Найденное историческое исключение

`:memory:.ses` —51байт ASCII, был отслеживаемым локальным session-файлом.
Высокодостоверные secret patterns не обнаружены. Его удаление **только из Git
индекса** подготовлено, файл на диске сохранён и теперь ignored. Других staged
изменений до этой операции не было; новые исходники/документы не были staged
автоматически. Commit/push не выполнялись.

Файл остаётся в старом локально доступном коммите `2e78c85`, достижимом также
из локального remote-tracking `origin/main`. Поэтому current audit PASS, а
history audit честно FAIL на одном известном historical artifact. Удаление в
новом коммите уберёт файл из текущего дерева, **не** из прошлых коммитов.
Полное удаление потребует отдельной согласованной перезаписи истории и, если
она опубликована, force push; это не выполняется как побочный эффект проверки.
Если когда-либо найдётся настоящий credential, сначала требуется его отозвать.
