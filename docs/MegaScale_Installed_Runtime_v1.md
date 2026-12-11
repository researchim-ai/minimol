# MegaScale: установка и общий интерфейс лаборатории

Срез 9 декабря 2026. Научные результаты не изменились:
[оценка 42k на TEST](MegaScale_Holdout_v1.md). Оба stability TEST использованы;
этот этап не обучает модели и не оценивает заново качество на targets.

Добавлены `minimol-megascale` и `minimol-lab megascale` с действиями
`inspect`, `verify`, `examples`, `predict`. Старый `minimol-lab stability`
сохраняет прежнюю 96k-модель и её отдельную область проверки.

```bash
minimol-lab megascale inspect --package /absolute/path/to/package
minimol-lab megascale verify --package /absolute/path/to/package
minimol-megascale examples --out /tmp/megascale-input.json
minimol-lab megascale predict --package /absolute/path/to/package \
  --input /tmp/megascale-input.json --profile candidate --out /tmp/megascale-42k.json
minimol-lab megascale predict --package /absolute/path/to/package \
  --input /tmp/megascale-input.json --profile ridge --out /tmp/megascale-602.json
```

`examples` создаёт синтетический пример входа, без экспериментального target.
`verify` проверяет SHA payload/runtime и выполняет smoke обоих профилей; это
проверка работоспособности, не новый benchmark. JSON содержит 1–4096 записей
`id`, `reference`, `variant`: 37–72 канонические аминокислоты, 1–2 замены,
одинаковая длина. WT вне контракта. Порядок и ID сохраняются; выходной файл
создаётся эксклюзивно, существующий файл не перезаписывается.

Профили: `candidate` — 42 077 параметров, `ridge` — 602. Выход — исходный
MegaScale ddG_ML regression score; экспериментальная калибровка и клиническое
применение не подтверждены. На использованном TEST у candidate ниже MAE, но
немного ниже Spearman, чем у Ridge; интервал разности MAE включает ноль.
Режим `inspect` показывает оба результата и область применимости.

## Что проверено

Wheel собран и установлен отдельно в `artifacts/megascale_installed_v1/installed`.
Неизменённый evaluated archive распакован во временный каталог вне checkout.
Изолированный Python `-I` загрузил все модули Minimol из установленного wheel.
Доступ к checkout `src`, `configs`, `data`, `artifacts`, сеть и исследовательские
модули оценки/обучения были заблокированы audit/import hooks.

Оба профиля воспроизвели сохранённые до оценки предсказания на всех **22 281**
входах. Максимальное расхождение: candidate **0**, Ridge **8.88e-16**.
Targets при replay не читались. Ridge сначала проверен с запрещённым импортом
Torch. Standalone inference не загружал pandas, sklearn, pyarrow, Transformers
или RDKit. Общий lab CLI использует обычные базовые зависимости лаборатории.

Оба установленных entrypoint проверены на обоих профилях. Receipt:
`artifacts/megascale_installed_v1/verification.json`; исполняемая проверка:
`scripts/check_megascale_installed_v1.py`. Runtime и веса не менялись.

Использованы существующие системные зависимости: **это не установка всех
зависимостей с нуля на чистой машине**. Ничего не опубликовано; новый профиль
не заменяет автоматически стабильный default общей серии.

## Оставшаяся очередь

1. Единый установочный сценарий для выбранного релизного набора: версии кода,
   пути к пакетам, SHA, notices, проверка inference. Затем отдельный прогон
   с чистыми зависимостями и зафиксированным окружением.
2. Реальный внешний агентский прогон существующего research benchmark:
   inference, поиск данных, обучение и воспроизведение. Scripted acceptance
   лаборатории уже есть; его нельзя выдавать за независимую оценку агента.
3. Свести готовность семейств в релизный список: RNA translation/stability,
   CYP, solubility, GB1 и этот short-protein stability. Для каждого сохранять
   свой endpoint, единицы, качество, ограничения и исходные условия данных.
4. Для следующего научного улучшения — новая когорта, желательно другая работа,
   аудит пересечения references и новый замороженный протокол. Старые TEST
   разрешены для технического replay, но не выбора архитектуры/гиперпараметров.

Пункты 1–3 развивают пригодность лаборатории и релиза; пункт 4 отдельно проверяет
биологическое качество. Перечень направлений не означает, что универсальные
модели по всей биологии уже готовы.
