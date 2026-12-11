# Чистая установка собственной серии: проверено

Срез 9 декабря 2026. Чистая установка зависимостей и повторная офлайн-установка
прошли на **Linux x86_64, Python 3.12.9, CPU**. Оба venv созданы с
`include-system-site-packages=false`; все установленные distributions и runtime
находятся внутри соответствующего окружения. Рабочие зависимости не наследуются.
Это проверка установки и inference, не новая оценка биологического качества.

## Результат и исправление

Первоначальный clean-прогон выявил реальную несовместимость: PyArrow 26.0.1
не импортируется с NumPy 1.26.4, хотя установка pip и `pip check` проходили.
В новом наборе `artifacts/own_install_release_v2/release` используется
**PyArrow 23.0.0**. Старый набор v1 и неудачный прогон сохранены.
Онлайн-окружение исправлено заменой одной зависимости; затем итоговый набор
зависимостей проверен заново **в другом чистом venv с нуля и без сети**.

- 35 зависимостей разрешены, сохранены как wheels и привязаны к SHA256.
- Wheelhouse: **351 645 502 байта**; локальный артефакт, не содержимое Git.
- PyTorch **2.7.0+cpu**, NumPy **1.26.4**, PyArrow **23.0.0**.
- `pip check` успешен в обоих окружениях после исправления.
- 23 профиля серии v2 прошли golden-example replay с максимальной ошибкой **0**.
- Оба evaluated MegaScale-профиля прошли verify/smoke.
- Во втором прогоне установка использует `--no-index --require-hashes`,
  socket connect/DNS заблокированы audit hook для pip и inference.

В 23 профиля входит экспериментальный BBB, чей выигрыш не подтверждён.
Успешная установка не меняет его статус. 25 профилей — конфигурации inference,
не 25 независимых архитектур. Веса, scientific source pins и используемые TEST
не менялись, новых fits и target queries не было. Собственные допустимые веса
Apache-2.0; исходные notices сохранены. Зависимости сохраняют собственные лицензии,
они не становятся Apache-2.0 вместе с нашими весами. Ничего не опубликовано.

## Воспроизведение без сети

Из корня проекта, системным Python с venv/ensurepip:

```bash
python3.12 scripts/replay_clean_offline_v1.py \
  artifacts/own_install_release_v2/release \
  --lock artifacts/own_clean_install_v1/lock/requirements-hashed.txt \
  --wheelhouse artifacts/own_clean_install_v1/wheelhouse \
  --out /tmp/minimol-own-clean-new
```

Выходной каталог должен быть новым. Установщик сверяет release assets и безопасный
список архивов до распаковки, разворачивает обе модели из неизменённых архивов,
создаёт изолированный venv, устанавливает зависимости по hash-lock, проверяет pip
и все профили. Runtime wheel проверяется по release manifest отдельно от hash-lock
сторонних зависимостей. В manifest — внутреннее подтверждение согласованности;
подлинность поставки требует доверенного источника SHA manifest.

Онлайн-вариант с исправленным ограничением PyArrow:

```bash
python3.12 artifacts/own_install_release_v2/release/install_own_release_v1.py \
  artifacts/own_install_release_v2/release --out /tmp/minimol-own-online-new
```

Онлайн-вариант разрешает прямые ограничения заново и поэтому может выбрать
более свежие зависимости; для точного повторения использовать офлайн hash-lock.
Поддержка других Python/ОС/архитектур и GPU в этом прогоне не проверялась.
Это локальный набор, скачать публичный пакет пока нельзя.

## Артефакты и проверки

- Исправленная поставка: `artifacts/own_install_release_v2/release/release.json`.
- Онлайн isolation/report: `artifacts/own_clean_install_v1/online_verified`.
- Офлайн isolation/report: `artifacts/own_clean_install_v1/offline_verified`.
- Точный lock и колесные SHA: `artifacts/own_clean_install_v1/lock`.
- Сами wheels: `artifacts/own_clean_install_v1/wheelhouse`.
- Итог исполнения/логи: `artifacts/own_clean_install_v1/execution_report.json`
  и соседние acceptance-каталоги.

Скрипты `check_clean_own_install_v1.py`, `lock_clean_wheels_v1.py` и
`replay_clean_offline_v1.py` разделяют проверку изоляции, построение hash-lock
и реальный офлайн-прогон. `complete_clean_own_install_v1.py` документирует
одноразовое завершение исправленного первого окружения, для новой установки
не нужен. Hash-lock включает зависимости приложения; pip/stdlib/интерпретатор
заданы базовым Python/ensurepip, не входят в этот wheelhouse.

Далее — внешний агентский прогон research benchmark и итоговый список релизных
семейств с честными task-specific метриками. Для новых улучшений модели нужна
новая когорта: оба stability TEST уже использованы.
