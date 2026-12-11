# Minimol Lab Alpha — три воспроизводимых исследования

8 декабря2026. Единая точка входа для локальных molecule/RNA/DNA workflows.
Она использует существующие typed research tools и research sessions: нового
планировщика, actor или REINFORCE нет. В runner добавлены9операций, всего304.
Это проверенный локальный starter, не опубликованный универсальный продукт.

## Запуск

Из установленного editable source checkout:

```bash
minimol-lab alpha list
minimol-lab alpha doctor all
minimol-lab alpha create molecules --out artifacts/my-molecule-study
minimol-lab alpha run artifacts/my-molecule-study
minimol-lab alpha verify artifacts/my-molecule-study
```

Для RNA/DNA заменить `molecules` на `rna`/`dna` и выбрать новый output directory.
Без установленного console entrypoint эквивалент:
`PYTHONPATH=src .venv/bin/python -m minimol.lab alpha ...`.

`doctor` сверяет наличие и идентичность локальных входов, выводит точные пути.
`READY_INPUTS` не означает, что исследование уже выполнено. Для внешнего Carbon
snapshot он проверяет наличие файлов; полные SHA весов и custom code проверяет
native step перед загрузкой. CUDA visibility не выводится из наличия весов.
Он не скачивает данные/модели и не предлагает заново разбирать записанные условия.

```bash
minimol-lab alpha status artifacts/my-molecule-study
minimol-lab alpha resume artifacts/my-molecule-study
minimol-lab alpha cancel artifacts/my-molecule-study
```

Продолжение пропускает успешные шаги с неизменными receipts; изменённые входы,
код или артефакты требуют нового исследования. Cancel кооперативный: текущий
ограниченный job может завершиться перед остановкой. Не перезаписывать каталоги.
Планы содержат зависимости, wall budgets и предел попыток. Их можно использовать
напрямую через `minimol.research_sessions`; отдельную схему исполнения не вводили.

## Молекулы: новое обучение и точное воспроизведение

План: `configs/lab/session_molecules_alpha_v1.json`.
535измеренных CYP3A4-substrate TRAIN/VAL строк,387/148; существующие group/scaffold
разбиения сохранены. Обучаются TRAIN-only constant/logistic/ExtraTrees; выбор
по validation AUROC. Затем новый fit через native reproduce и проверка всех
численных export arrays, split и validation predictions.

Локальная проверка:3шага, около2.8s. Выбрана ExtraTrees: validationAUROC0.646199,
AUPRC0.670635, Brier0.229097. Эти цифры относятся к прежнему development-пулу,
не новой независимой оценке и не сравнению с сильными моделями.

## RNA: воспроизведение обучения и native API

План: `configs/lab/session_rna_alpha_v1.json`.
Повторяется фиксированный seed11 Sugimoto observed-region MRL рецепт:
20,633параметра,30полных эпох,390optimizer steps, CPU2threads. Новый fit точно
совпал с сохранённым reference по tensors и validation predictions; normalization
совпала. Далее проверяются контракт inference bundle, single-model предсказания
и replay относительно сохранённых prediction references.

Локальная проверка:5шагов, около11.9s. Native inference здесь использует прежний
пакет seed11; новый fit отдельно доказал точное равенство его исходному training
reference. Нового bundle из трёх переобученных seeds этот workflow не строит.
Закрытые TEST-targets не декодируются. Replay проверяет воспроизводимость API,
а не качество на новом биологическом наборе. Ограничения endpoint/контекста
остаются в [RNA workflow guide](Agent_RNA_Workflows_v1.md).

## DNA: исходная последовательность, GFF и Carbon-A

План: `configs/lab/session_dna_alpha_v1.json`.
Берётся заранее заданное окно NC_001133.9[98304,100344) исходной yeast assembly
GCF_000146045.2. Координаты фиксированы до чтения CDS labels, замены окна по
метрикам нет. Original GFF преобразуется в бинарную CDS-union двух цепей с
обрезкой по окну. Проверяется local Carbon snapshot, выполняются native
предсказания и сравнение, затем проверка payload run.

Локальная проверка:5шагов, около9.2s, GPU0 RTX3090Ti. На этом маленьком2040bpокне
F1=1.0, Brier0.000172824,4080scorable strand bases. Это один publisher eval/seen
фрагмент, а не новый полноценный benchmark, не общий gene-level результат
и не unseen test. Не сравнивать его с ранее опубликованными Mycena/Coccidioides
macro-strand метриками: новый CLI считает pooled-strand score по record.
Собственная DNA-модель здесь не обучается. Полный gene decoder — отдельный
upstream workflow из [Carbon-A Lab](Carbon_A_Lab_v1.md).

DNA-job требует явный `device: cuda:0`; runner открывает только GPU0.
На машине, где sandbox скрывает CUDA, запускать разрешённый host/GPU runner.
CPU workflows оставляют CUDA скрытой. Отсутствие CUDA не исправляется тихой
сменой устройства или точности.

## Данные, веса и перенос

[Каталог](../configs/lab/alpha_v1.json) хранит пути к планам, обязательным assets,
file pins, устройствам и scope. Источники и условия уже записаны в
[DATASETS](../DATASETS.md), [CSV Lab](CSV_Lab_v1.md),
[RNA sources](../LICENSES/RNA_External_2022_Source_Review_v1.md),
[yeast manifest](../configs/data/carbon_yeast_gene_eval_v1.json).
Carbon остаётся сторонней Apache-2.0 моделью; лицензия модели не переносится
автоматически на все reference datasets. Own weights — Apache-2.0.

Git содержит код/планы/условия, не raw datasets или веса. Чистый Git-клон без
локальных assets честно покажет INCOMPLETE. Собственные bundles пока доступны
в локальном release kit; публичный download/bootstrap всех assets ещё не готов.
Для другой машины нужны source checkout, зависимости и указанные входы.
Изолированная установка одного wheel не заявлена: текущий runner использует
checkout-relative configs/cache. Локальный путь Carbon берётся из snapshot;
при переносе записать новый явный путь, сохранив хеши payload, и обновить pin
snapshot в своей копии каталога перед созданием новой сессии.

`scripts/check_lab_alpha_relocation_v1.py` скопировал исходники/configs и molecule
CSV в другой checkout, проверил import origin, выполнил свежие train/reproduce/
verify. Результат PASS. Это проверка переноса путей с имеющимися dependencies,
не clean-machine installation и не проверка переносимости всех GPU dependencies.

## Проверки и следующий релиз

Локально выполнено13jobs в трёх studies; verify PASS у всех. Повторный resume
не добавил попыток и не переобучал модели.55релевантных тестов прошли; они
покрывают новый starter, typed tools/session engine, RNA workflows, Carbon и CSV.
Итоги: `artifacts/lab_alpha_v1/execution_report.json`, отдельные acceptance.json
в каждом study. Программные прогоны не являются оценкой независимого агента.

До внешнего релиза остаются: воспроизводимое получение/размещение всех assets,
чистая установка зависимостей на другой машине и независимый агентский прогон
с сохранёнными provider/model/settings, transcript, budgets и usage receipts.
Нельзя объявлять время scripted acceptance расходами/качеством LLM-агента.
Протокол: [Lab Alpha external-agent evaluation](Lab_Alpha_Agent_Protocol_v1.md).
Следующая очередь собственной DNA-модели остаётся прежней: verified TRAIN-GFF,
phase/boundary labels, затем один ограниченный structured-head pilot.
