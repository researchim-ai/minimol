# Следующий содержательный рецепт: перенос функции ансамбля на соседства train-ДНК

## Почему это следующий шаг

Наш фиксированный ансамбль на validation имеет MAE0.37486; лучший1.884M student
0.38618, Malinois0.38182. Чтобы пройти Malinois на этой выборке, нужно закрыть
примерно39% текущего разрыва student→teacher. Переключения MAE/MSE/L1KL в коротком
refinement и простое усиление KD на старых входах не обеспечили этого.

Диагноз из reg_distill_fit_diagnosis_v1: student–teacher MSE примерно0.0123 на train
и0.0328 на validation. Teacher на самом train не лучше student по MAE (0.2123 vs
0.2117 в фиксированном probe), зато заметно лучше на validation. Это наблюдение
поддерживает гипотезу недостаточного переноса функции ансамбля за пределы train
точек; оно **не доказывает** единственную причину и не исключает ограничения ёмкости.
Поздний KD на тех же точках не знакомит student с этой функцией между ними.

DEGU показывает пользу distillation на изменённых входах с повторным вычислением
teacher targets: [официальная статья](https://www.nature.com/articles/s44387-025-00053-3).
Связанная идея perturbation distillation обсуждается в
[AlphaGenome preprint](https://www.biorxiv.org/content/10.1101/2025.06.25.661532v1.full).
Их размеры, organisms, endpoints и бюджеты иные. Здесь не заявляется reproduction,
перенос опубликованных метрик или полноценная DEGU uncertainty model.

## Реализация одного нового опыта

Сохраняем ConstructRegV2, **1,884,227 parameters**, то есть примерно2.18×меньше
Malinois. Учитель — наш фиксированный ансамбль50/50; на inference его нет.
Новых архитектур/attention-глубин/seed sweeps в этой stage нет.

1. Берём все627661 train родителей текущего public author cache. Для каждого
   создаём одну воспроизводимую DNA-соседку:1% оснований (обычно2SNV/200bp), только
   ACGT substitutions без повторного выбора позиции. N, длины и padded tail неизменны.
2. Исключаем exact/RC совпадения с исходным train, validation, public test inputs
   и ранее созданными соседками. Из test parquet читается **только sequence column
   для blacklist**, никогда activity/SE/labels/metrics. Никаких hidden-label
   решений, геномных координат с test или pseudo-targets для held sequences.
3. Пересчитываем ансамбль на новых train-соседках в FP32. Сохраняем codes, число
   замен и новые surrogate predictions в ignored artifacts; SHA всех массивов,
   original train order/teacher/checkpoints фиксируются. Original teacher parity
   проверяется на1024cleantrain перед оптимизацией с ранее принятым численным
   допуском max.005/mean.0005; input/weight/order identity проверяются строго.
4. Во время обучения каждый train-parent появляется раз за эпоху. В половине
   случаев student получает исходник, в половине — его соседку. Локальная coin
   зависит от checkpointable sampler state и batch ids, **не потребляет** sampler
   или model RNG. Поэтому порядок родителей совпадает со старым loader; полный
   mid-epoch replay проверяется тестом.
5. Loss: teacher-MSE на обоих типах входов +0.1measured-Huber(beta.5) только на
   немутированных примерах. Оригинальная measured target удаляется из batch для
   мутированных строк; для них есть только surrogate target. Число mutant/clean
   предъявлений сохраняется. Experimental label coverage отличается от контроля,
   это осознанное изменение supervision/data recipe, не чистая архитектурная ablation.

Количество новых **экспериментальных** меток равно0. Новые предсказания не означают
биологического подтверждения эффектов SNV. Два учителя не дают автоматически
калиброванную uncertainty, поэтому здесь она не используется как доказанный вес
доверия. Данные и производные остаются LOCAL_USE, без скачивания новых источников
и публикации. Генерация меток зависит только от train-входов и frozen teacher.

Старт — тот же RC checkpoint SHAa3c8de23…; seed11, AdamW1e-4/.01,
3epochs/3681steps/BF16/512, cosine, batch-correctedEMA. Исторический reference —
завершённый same-init teacher-MSE pilot0.38618195 с теми же parent exposures и
updates; это не новый рандомизированный concurrent control. Старый weakKD0.38618071
также остаётся обязательным ориентиром. Изменяется покрытие input function и
число истинных label предъявлений, а не число параметров.

## Ресурсы и проверка

Один stage `artifacts/reg_construct_neighborhood_v1`, GPU0only, cumulativecap1200s.
Остаток original allocation наследуется после фактических475.779804877s recovery
и уже списанных474.799393926s первоначального loss-pair. Новые часы не выдаются.
В cap входят mutations, teacher loading/parity/profile, pseudo-target generation,
student training и export. Никаких суток ожидания или автоматических повторов.

Перед большим cache выполняется реальный FP32 teacher profile на GPU0. Admission:
cache estimate с запасом30% + actual same-shape3epoch cost с запасом20% +90s export.
Если полные3epochs не помещаются — NOT_ADMITTED, без укорачивания horizon. При
слишком медленном cache generation student не запускается на частичном наборе.
Код/scripts/tests/manifest/parent inputs замораживаются до GPU запуска.

Validation использует исходные реальные метки. В отчёте per-cell/strata MAE,
clean/mutant train teacher-fit и validation teacher-fit, число предъявлений,
best-step, hashes. Best включает начальный checkpoint. Продолжение допустимо при
>=.25%MAE gain над обоими previous references, descriptive negative locusCI и
<=.5%regression guards клеток/strata; отдельно gate Malinois0.38182421 и прежний
более строгий target0.37800597. Один seed и многократно использованная validation
не превращаются в независимую superiority confirmation. Test labels закрыты.

## Как принимаем следующее решение

- Если student лучше воспроизводит teacher и проходит measured-validation gate:
  подтвердить рецепт на независимых seeds до нового публичного заявления.
- Если даже train-neighborhood teacher-fit почти не меняется: проверить
  достаточный optimization horizon и архитектурную ёмкость/feature transfer.
  Следующий architecture candidate должен сохранять полезные признаки двух
  ветвей teacher при <=2.05M, а не добавлять случайный блок к старому backbone.
- Если train fit улучшается, а validation нет: расширять measured training
  разнообразие с assay-specific targets и overlap audit. Sahu/SuRE/lentiMPRA
  нельзя смешивать в одну шкалу Gosai без отдельного обоснования.

Автоматического follow-on на любой из этих веток нет: сначала завершённый отчёт.

Код: construct_neighborhood.py / construct_neighborhood_finish.py;
команда `PYTHONPATH=src .venv/bin/python scripts/run_construct_neighborhood.py`.
