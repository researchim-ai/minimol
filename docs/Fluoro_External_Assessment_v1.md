# Fluoro85k: проверка на другой работе и отрицательный результат переноса

Выполнена отдельная оценка неизменённой Fluoro85k на
`GFP_AEQVI_Sarkisyan_2016`, ProteinGym revision
1ea2aa10a328cc085b64328e790c54755fe32b10. Источник:
[Sarkisyan et al.,Nature2016](https://doi.org/10.1038/nature17995).
Модель и controls обучены только на двух Somermeyer2022 GFPs. Ни новых fit,
ни выбора checkpoint, ни настройки порогов/весов по внешнему набору нет.

## Зафиксированная оценка

Все четыре метода закреплены по SHA до numeric-label assessment:
Fluoro85k, исходные Ridge/ExtraTrees и negative mutation count. Внешние признаки
получены тем же замороженным601feature runtime. Контрольные numerical arrays
взяты из точного технического replay прежнего эксперимента.

Первый input-only freeze отклонён: один полный mutated protein совпал с прежним
cold Q8WTC7 вариантом. Совпадений с TRAIN/inner-validation нет. По исходному assay
это H169L; в прежнем cold он был многозаменным вариантом другого reference.
До любых внешних numeric-label запросов правило уточнено: исключить **все** exact
full-sequence matches с любыми прежними train/validation/cold ролями.
Исключена1из51,714processed строк; осталось **51,713**.

Сохранены первоначальный protocol `fluoro_external_v1.json`, audit пересечения
и снимок initial runner. Исполненный protocol —
[fluoro_external_v2.json](../configs/research/fluoro_external_v2.json).
Уточнение основано только на последовательностях, не значениях phenotype или
метриках. После исключения все mutant/reference reconstructions точны.

Порядок: input-only freeze → все four-method predictions → prediction hashes →
запрос численных DMS_score → assessment. Runtime/config/weights/controls/source
hash locks проверяются на каждом шаге. Arrow filters не обещают byte-level
изоляцию target pages смешанных raw shards. Внешние targets не используются для
fit/selection. Publisher storage `train` не является нашим обучающим split.

## Результаты всех методов

Spearman по51,713вариантам:

- ExtraTrees **0.563294**.
- Negative mutation count **0.546487**.
- Ridge **0.491788**.
- Fluoro85k **0.404537**.

Neural−ExtraTrees: **−0.158757**. Между внутренней validation0.866511 и внешней
работой0.404537 — существенный разрыв, но это разные cohorts/assays, не единая
оценка деградации на одной шкале измерений. **Подтверждённой переносимой модели
яркости пока нет.** Не менять модель по внешнему результату и потом называть
этот же набор новым test. Теперь он consumed.

Заранее предусмотренная secondary проверка внутри групп с одинаковым числом
мутаций и≥50rows: macro Spearman neural **0.096623**, Ridge **0.123178**,
ExtraTrees **0.098148**. У mutation-count baseline он undefined: оценка внутри
каждой такой группы постоянна. Значительная часть высокой общей корреляции
controls связана с различием числа мутаций, а тонкое ранжирование замен слабое.
Это описание результатов, не доказательство причинности.

Для одиночных замен (1,083rows после исключения) округлённые оценки:
neural **0.299**, Ridge0.243, ExtraTrees0.159.
Это один secondary subgroup, не новый primary win: не было отдельной поправки
на множество сравнений/независимого подтверждения. Все11count groups и их размеры
сохранены, не выбирается только удобная группа.

## Что показала проверка признаков

Label-free аудит выявил сдвиг входного распределения:

- 60%значений20мерного reference-composition блока находятся вне TRAIN диапазона;
  хотя бы одна такая координата есть у100%внешних строк.
- Почти100%variant-composition строк выходят за TRAIN диапазон хотя бы в одной
  координате. Максимум абсолютного TRAIN-standardized значения — около12.64.
- В substitution-count block встречаются редкие координаты с |z| до224.5.

Это указывает на ограниченность признаков/нормализации по двум training references,
но не устанавливает, что только они вызвали провал. Не проводилось test-time
clipping/замены признаков/повторной калибровки и не заявляется найденное улучшение.
Увеличение числа параметров само по себе из этих результатов не следует.

## Воспроизведение и инструменты

```bash
PYTHONPATH=src .venv/bin/python -m minimol.lab fluoro-external freeze --out artifacts/new-external-check
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m minimol.lab fluoro-external predict artifacts/new-external-check
PYTHONPATH=src .venv/bin/python -m minimol.lab fluoro-external assess artifacts/new-external-check
```

Это повтор известной оценки, не свежий слепой test. Старые runs не перезаписываются;
изменённый protocol/model/control/input lock вызывает отказ. Новый input-only
freeze использует тот же явный exclusion rule и ожидаемые publisher counts.
Новые numeric data не скачивались: использованы cached pinned DMS shards.
[Данные/пути/условия](../configs/data/fluoro_external_v1.json),
[атрибуция и ограничения](../LICENSES/Fluoro_External_v1.md).

Метрики независимо воспроизведены через SciPy Spearman после исходного rankdata/
correlation расчёта.10релевантных тестов проверяют input-only exclusion, изменение
pins, отказ до target access при изменении predictions и count-confounding.
Артефакты: `artifacts/fluoro_external_v1/run/assessment.json`,
`artifacts/fluoro_external_v1/verification.json`, `execution_report.json`.
Другая публикация не означает независимую лабораторию; здесь та же GFP-family,
возможны общие авторы и публичное знание benchmark. Private/contamination-free
и heldout-family claims не делаются. Ни авторские, ни прежние own weights не менялись.

## Следующая научная очередь

1. Сохранить Fluoro85k как ограниченный prototype; не включать в default series
   как подтверждённый универсальный fluorescence expert.
2. Для будущего переноса использовать protein-level validation, а не только новые
   комбинации мутаций тех же training proteins. Внутренние0.867не доказали transfer.
3. Проверить представления с контролируемыми шкалами и меньшей зависимостью от
   глобального reference composition. Выбирать рецепты на TRAIN-only/protein-level
   development; current cold и Sarkisyan больше не являются свежими tests.
4. До нового обучения подобрать дополнительные measured proteins/study с точными
   источниками/условиями и заморозить новый независимый holdout. Отдельно оценивать
   within-count/substitution ranking и общий mutation-count shortcut.

Нет обещания100%улучшения. Результат этого шага — корректный внешний benchmark,
выявленный duplicate и конкретная граница применимости уже обученной модели.
