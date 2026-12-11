# Stability96k: переносимый пакет и общий CLI лаборатории

Проверенная модель стабильности доступна через `minimol-stability` и
`minimol-lab stability`. Это новая упаковка **тех же** весов и quality receipt
из [первой TEST-оценки](Protein_Stability_Holdout_v1.md), без нового обучения,
выбора гиперпараметров или чтения исходных TEST-меток.

## Что исправлено

Исторический пакет проверял runtime по абсолютным/относительным путям файлов
исходного checkout. Он работал в исследовательском окружении, но не был
самостоятельно переносимым. Исторические веса, manifest и код не изменены.

Новый `src/minimol/stability_runtime.py` разрешает установленные модули по их
именам и сверяет байты через фактический `module.__file__`. Пакет содержит ровно
три прежних neural checkpoint, прежний Ridge, metadata, quality/verification
receipts и source/weight notices. SHA-256 всех четырёх обученных payloads совпадают
с исходными. NumPy/Torch достаточно для отдельного `minimol-stability`;
`minimol-lab stability` также использует обычные базовые зависимости лаборатории.
Сеть, исходные таблицы и исследовательские orchestrators для предсказания не нужны.

Рабочие файлы:

- Wheel: `artifacts/stability_portable_v1/dist/minimol-0.1.0-py3-none-any.whl`.
- Пакет весов: `artifacts/stability_portable_v1/package`.
- Архив: `artifacts/stability_portable_v1/minimol-stability-router-96k-portable-v1.tar.gz`.
- Воспроизводимая упаковка: `scripts/package_stability_portable_v1.py`.
- Проверка установленного runtime: `scripts/check_stability_portable_installed_v1.py`.
- Хеши/размеры: `artifacts/stability_portable_v1/package_receipt.json`.

Все артефакты локальные, не публичные download links. В Git идут код и инструкции,
не веса/исходные таблицы. Apache-2.0 относится к допустимым собственным весам;
CC-BY оригинальных данных и MIT processed distribution записаны в SOURCE_NOTICE.

## Пример запуска

Установить локальный wheel в выбранное окружение с уже доступными зависимостями:

```bash
python -m pip install --no-deps /home/user/workspace/minimol/artifacts/stability_portable_v1/dist/minimol-0.1.0-py3-none-any.whl

minimol-stability verify \
  --package /home/user/workspace/minimol/artifacts/stability_portable_v1/package

minimol-lab stability inspect \
  --package /home/user/workspace/minimol/artifacts/stability_portable_v1/package

minimol-stability examples --out /tmp/minimol-stability-input.json

minimol-lab stability predict \
  --package /home/user/workspace/minimol/artifacts/stability_portable_v1/package \
  --input /tmp/minimol-stability-input.json \
  --out /tmp/minimol-stability-output.json

minimol-stability rank \
  --package /home/user/workspace/minimol/artifacts/stability_portable_v1/package \
  --input /tmp/minimol-stability-input.json \
  --out /tmp/minimol-stability-ranked.json
```

Путь пакета может быть другим после копирования/распаковки; checkout не требуется.
`examples` создаёт синтетические записи только для проверки формата, не
биологический benchmark. Выход писать вне директории весов: состав этого пакета
зафиксирован manifest. Существующий output не перезаписывается.

## Контракт для агента

- `inspect`: JSON-контракт, параметры, метрики, область применения и ограничения.
- `verify`: целостность payload/runtime, формы весов, конечность значений и
  фактическое число параметров.
- `predict`: список1–4096 записей с ровно `id/reference/variant`; ID/порядок
  сохраняются. Reference37–72 канонических AA, максимум2замены.
- `rank`: убывание processed stability score, устойчивые ties по input order,
  `input_index` и `rank` в результате. Только один reference на вызов;
  ранжирование разных белков вместе отклоняется.

WT → архитектурный0; single → три additive-сети; double → Ridge. Всего95,837
параметров, а не одна31kсеть. Выход содержит branch, mutation_count, число
вычисляемых параметров, единицы, scope и актуальный статус `test_now_consumed`.
Seed disagreement не является калиброванной неопределённостью. Прогноз не имеет
установленной kcal/mol-калибровки или доказанного in-vivo/clinical применения.
Невалидные входы, подменённые веса/runtime, symlinks и неожиданные файлы пакета
отклоняются; тихой подстановки значений нет.

## Проверки переноса

Wheel собран и установлен в отдельный target. Архив распакован во временную
директорию вне checkout. Новый Python запущен с `-I`, оригинальные `src/configs/data`
и все старые artifacts (кроме самой установленной wheel-копии) запрещены audit hook.
Сеть и импорты Carbon/Transformers/research backends также запрещены.

Все **23,067 сохранённых предсказаний router совпали точно**, max_abs_error=0.
Это воспроизведение фиксированных прогнозов, не новая TEST-оценка: targets не
читались и метрики не использовались для выбора нового рецепта.
Проверены установленные entrypoints, общий CLI лаборатории, verify, examples и
rank. Все импортированные `minimol.*` взяты из установленной копии. В отдельном
runtime не загружались pandas/sklearn/pyarrow/Transformers/RDKit.

Ограничение проверки: системные зависимости переиспользованы; скачивание и
установка всех dependencies на чистую машину не выполнялись. Этот факт отражён
в `artifacts/stability_portable_v1/installed_verification.json`, а не скрыт за
формулировкой «полностью чистая установка». Старые RNA/CYP/Solv/GB1 пакеты
и их default registry не заменены.

Качество не изменилось: TEST MAE0.820593/Spearman0.614232, Ridge0.831518/0.599581,
ExtraTrees0.807399/0.575705. Интервал разности MAE с Ridge включает ноль.
**Эти12 TEST-белков использованы**: не подбирать на них новые гиперпараметры,
ветвления или смеси. Следующие научные улучшения требуют нового протокола и
свежего holdout; интеграция runtime не является новой победой по качеству.
