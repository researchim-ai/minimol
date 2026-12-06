# Следующий этап: Minimol как среда обучения для молекул и биологии

Пользователь возвращает приоритет к платформе. Reg — сохранённый предиктор и
пример обученной модели, а не единственная цель проекта. Новые Reg-прогоны
не входят в этот этап. Уже разрешённый запуск 3.60M учитывается отдельно;
не занимать его GPU0 параллельным обучением. Эта смена приоритета сама по себе
не является командой прервать процесс.

## Что уже есть и чего пока нет

В `src/minimol/environments/` реализованы схемы, `reset/step`, бюджеты, query/
submit/abstain, public/private bundles, HTTP, Gymnasium и адаптер tools для TRL.
Локально выполнены 32 train-эпизода на SatMut и lipophilicity, 128 раскрытий.
Это software smoke, не обученная политика и не результат по качеству решений.

Доступны 22 локальных ADMET endpoint, SatMut Edit, собственные Reg-модели,
RetroRank-прототип и публичный аудит RetroEnv. RNA/protein/CDS остаются отдельными
направлениями; CDS-метрики на synthetic не считать реальной биологической оценкой.
RetroRank ещё не обучен, chemistry verifier/route-search benchmark не завершён.

## Первый цельный продукт

Агент получает кандидатов и условия, выбирает несколько измерений при ограниченном
бюджете, наблюдает результаты и выбирает кандидата либо отказывается. Поддержать
две модальности через общий контракт, сохраняя отдельные научные метрики:

- Mol-Select: молекулы, одна измеренная endpoint-задача и явно заданная цель.
- Bio-Edit: reference/варианты/assay/cell, измеренные коэффициенты эффекта SatMut.

Нынешняя максимизация lipophilicity — упражнение, не поиск хорошего лекарства.
Перед продуктовым molecular benchmark нужен target interval или другой
обоснованный endpoint. Не складывать rewards разных единиц без явной политики.
Политика может быть алгоритмом, маленькой сетью или LLM. Verifier/host, а не LLM,
определяет допустимость действий, стоимость и итоговую оценку.

## Исполнимая очередь

1. **CPU data/protocol gate.** Проверить реальные train/validation bundles,
   provenance и права, exact identity и scaffold/family пересечения. Сохранять
   official test нетронутым; карантинить конфликтующие train-строки отдельно.
   До fit зафиксировать пулы, objective, группировку, query budgets и seeds.
   Расширить molecular objective до целевого диапазона с отдельной явной
   семантикой; raw измерения сохранить, не переименовывать суррогаты в эксперимент.
2. **Evaluator и обучаемый CPU baseline.** Общие пулы и бюджеты для random,
   fixed predictor, небольшого supervised ranker и acquisition policy.
   Обучение только на train; validation через host без обновлений. Показать
   selected utility, regret, query curve, стоимость, invalid/abstain/latency.
   Bootstrap по biological/scaffold groups; seeds/шаги не считать независимыми
   объектами. Host-only oracle использовать только для оценки.
3. **Первый LLM-policy pilot.** Сначала изолированный совместимый TRL и tiny
   multi-generation tool rollout, затем короткий фиксированный pilot, если
   интерфейс и split firewall проходят. Локальная версия TRL0.27.2 не имеет
   нужного environment_factory; не менять замороженные общие dependencies.
   Behavioral SFT обучает протоколу, random trajectories не являются экспертными.
   Сравнение с CPU policy обязательно; LLM не объявляется полезнее по размеру.
4. **Инструменты и другие среды.** Наши ADMET/Reg — помеченные predictors,
   RDKit — вычисляемые свойства/проверки. Затем Retro environment: generator,
   stock, route verifier, constraints и стоимость. Новые RNA/protein/ADMET задачи
   подключать отдельными backend с проверенными assay/splits/rights.

Первый milestone: один воспроизводимый обученный policy benchmark на молекулах
с переносом на новые группы, общий формат эпизодов с Bio-Edit, одна команда
обучения и одна оценки. Не запускать 22 endpoint или новую широкую GPU-кампанию.
Новые GPU-пилоты требуют собственного короткого протокола/compute ledger;
оставшийся Reg-бюджет не считать бюджетом всей платформы.

## Проверки среды и границы утверждений

Неизвестные outcomes не входят в observation, reward не использует скрытый
максимум для shaping. Отдельные parallel rollouts не делят состояние. Ограничить
повторные reset held-out pool. Произвольный Python в процессе evaluator не
является sandbox: для недоверенной LLM нужны public-only процесс/контейнер и
ограниченный tool API. Собственный HTTP API не объявлять совместимым OpenEnv
сетевым протоколом без реализации и проверки соответствия.

Это обучение на ретроспективно измеренных библиотеках, не биофизический симулятор
и не лаборатория. Для новых сгенерированных структур предсказанный reward явно
отделяется от измеренного; совпадение с одной reference route не доказывает
возможность синтеза. Публикация данных/весов остаётся отдельным действием.

Опорные интерфейсы:
[Gymnasium Env](https://gymnasium.farama.org/api/env/),
[TRL environments](https://huggingface.co/docs/trl/openenv).
Текущая реализация: `docs/Minimol_Env.md`; портфель: `docs/Data_Portfolio_2026_11_27.md`.
