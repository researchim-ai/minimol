# TRAIN-CV: регуляризация и компактная поправка к Ridge

Получен **development-кандидат42,077параметров**, прошедший заранее заданные
TRAIN-CV и validation-критерии. Новый14-reference TEST не читался; это ещё не
подтверждённая TEST-победа. Предыдущий [NO-GO](MegaScale_Training_v1.md) сохранён.

## Что зафиксировали до запусков

Протокол: `configs/research/megascale_cv_v1.json`.
Runner: `scripts/train_megascale_cv_v1.py`.
На прежнем fresh TRAIN223,085вариантов/219references/43компоненты строятся
пять component-group folds. Компонента целиком попадает в один fold; исходные
validation/test references не допускаются. Fold membership сохранён до загрузки
численных TRAIN-targets. Это developmental CV, не независимое исследование.

Проверены только шесть заданных рецептов:

- Ridgeα1,10,100.
- Ridgeα10 + residual mean с силой0.1,0.25,0.5.

Один residual architecture182→64→32→1,13,825parameters, shared additive site
encoder с dropout0.2. Последний слой стартует с нуля, поэтому начальный прогноз
точно равен Ridge. На fold-TRAIN fit Ridge, затем residual от его **in-sample**
прогнозов; исключённые компоненты не участвуют ни в одном fit. Residual targets
делятся на weighted std только fold-TRAIN, без centering. AdamW lr0.0003,
weight_decay0.01,gradient clip5; seeds11/29/47,2000updates,batch4096. Иерархические
row weights прежние: equal component→equal reference→equal row.

Итого15Ridge fits и15residual fits на folds. Три strength — вычисления над
одним фиксированным ансамблем, не45обучений. Рецепты меняют несколько частей
regularization/architecture одновременно; это не causal ablation одного фактора.
Выполнение последовательное, без прежнего конкурентного threadpool запуска.

Выбор только по OOF: component MAE ниже Ridge10, component Spearman не ниже
Ridge10−0.01, reference MAE не выше baseline×1.01, MAE лучше минимум на3/5folds.
Из прошедших — минимальный component MAE, lexical tie; fallback — Ridge10.
Отдельные случайно удачные seed/checkpoint не выбираются.

## Результаты TRAIN-CV и зафиксированный выбор

OOF component MAE / Spearman по43компонентам:

- Ridgeα1:0.725975 /0.549139.
- Ridgeα10:0.727813 /0.544482.
- Ridgeα100:0.734206 /0.526717.
- Residual strength0.1:0.725397 /0.547421.
- Residual strength0.25:0.722563 /0.550707.
- **Residual strength0.5:0.720070 /0.553088**.

Выбран `residual0.5`; его MAE лучше Ridge10 на5/5folds. OOF-результат используется
для выбора параметров и потому не является несмещённой итоговой оценкой.
Обучающие части folds пересекаются;43компоненты не означают43независимых
лаборатории или доказанно разных семейства.

`selection.json` записан **до чтения validation-targets** в этом runner. Затем
на полном TRAIN с нуля обучены ещё3residual-сети; fullTRAIN Ridge10 взят из
совместимого cache. `final/model_lock.json` закрепил веса, scale и selection
перед первым чтением validation. Суммарно18завершённых neural fits/15Ridge fits.
ExtraTrees не переобучался: TRAIN/features/weights совпадают с исходным контролем.

## Один development check выбранного рецепта

На прежних10validation references/8компонентах/14,651варианте:

- **Выбранный residual0.5: component MAE0.650541 /Spearman0.599231**.
- Ridge10:0.654247 /0.589654.
- ExtraTrees:0.740945 /0.469317.
- Reference MAE:0.675838 против Ridge0.679449.

Наблюдаемое снижение component MAE против Ridge около0.57%, критерий продвижения
пройден без переключения метода после validation. Выигрыш MAE на5/8компонентах.
Descriptive post-outcome bootstrap по компонентам (20,000draws,seed20261209)
даёт разность MAE[-0.018114,0.008762], включающую ноль. Это **не** установленное
статистическое превосходство. Гипотеза возникла после прежних результатов этой
validation; она не превращается в новую слепую оценку. Новый TEST всё ещё нужен.

Новая схема:602параметра общего Ridge +3×13,825нейронных =**42,077**. Это
композиция моделей, не одна42kсеть. Старое additive mean95,235parameters хуже
на этой validation, но менялись architecture/regularization/target treatment;
выигрыш нельзя приписать только одному изменению или количеству данных.

## Локальный research-кандидат

Пакет: `artifacts/megascale_cv_v1/package`.
Он копирует финальные weights byte-for-byte, содержит source notice/Apache-2.0
для допустимых собственных весов, model metadata и development quality receipt.
Входные таблицы и targets в пакет не включены. В default own-series он не добавлен.
Старый оценённый96k portable-пакет не менялся.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.megascale_candidate inspect \
  --package artifacts/megascale_cv_v1/package

PYTHONPATH=src .venv/bin/python -m minimol.megascale_candidate predict \
  --package artifacts/megascale_cv_v1/package \
  --input artifacts/megascale_cv_v1/example_input.json \
  --out /tmp/minimol-megascale-candidate.json
```

Формат: список `id/reference/variant`;37–72canonicalAA, **1–2несинонимичных
замены**. WT не входит в этот training-контракт и отклоняется. Результат:
raw upstream ddG regression score, не установленная экспериментальная
калибровка kcal/mol; seed disagreement не calibrated uncertainty.
`new_test_assessed:false` относится к новому14-reference holdout. Старый
12-reference TEST остаётся used/consumed и не становится свежим тестом модели.

Runtime требует NumPy/Torch и совместимый текущий код; он не читает данные
исследования при predict, проверяет payload и байты feature/runtime модулей.
Для **этого нового кандидата** отдельная установленная wheel-проверка пока не
выполнялась; прежняя96k portable-проверка не наследуется автоматически.

## Проверки и следующий этап

`scripts/check_megascale_cv_v1.py` независимо проверяет6OOF methods,
reference→component aggregation,30fold-specific models,32sample records/fold,
фиксированные mixtures на всех223,085OOFстроках, TRAIN-choice, linked final lock,
validation gate,64final-record replays и точный повтор cached controls.
Максимальное checkpoint CPU/GPU расхождение2.09e-7. Native-package replay96
validation-вариантов:4.48e-8. Все артефакты локальные и Git-ignored.

Подготовка RAM inputs13.96s, CV+final-fit+development suite49.90s на этом хосте.
Это не обещание throughput на другой машине. Новые raw queries, загрузки,
TEST-оценка и публикация в этом этапе не выполнялись.

Следующий научный шаг — заморозить этот кандидат, controls и paired metrics
до **одной** оценки нового14-reference TEST. Не расширять strength grid и не
перестраивать routing на основании уже просмотренной validation. При отсутствии
подтверждения на TEST сохранить отрицательный результат; затем для следующих
изменений нужен новый evaluation-протокол/holdout. Даже положительный исход
не устанавливает лидерство на всех белковых задачах или independent-lab перенос.
