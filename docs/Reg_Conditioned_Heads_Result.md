# Результат: условный корректор не устранил проблему переноса

Продолжение завершено за199.692793258s наGPU0 при cap600s, без нового allocation.
Обучены все три фиксированных20epoch/1540update варианта на627661train. Повторно
используемая validation58811; новых test benchmarks не было. Протокол и источники
закреплены в Reg_Conditioned_Heads_Protocol.md, старые runs не перезаписаны.

## Результаты

Исходный fittedprefix:MAE0.38433579, strong0.76543713. Reference для guards —
прежняя основная сеть:MAE0.38618, strong0.75302.

- **base_only:**1,884,454параметра, всего227новых trainable. RawMAE0.38456381,
  strong0.76854228. Единственный guard-candidate — epoch0, исходная сеть без
  новой коррекции (MAE0.38618137); это не новый улучшенный результат.
- **plain continuation:**2,039,033параметра. MAE0.38429883, strong0.76562351.
  Ни один epoch не прошёл guard.
- **conditioned:**2,039,129параметров. MAE0.38426096, strong0.76926941.
  Ни один epoch не прошёл guard.

Каждый checkpoint проверен полным forward наvalidation после reload. Snapshot
minimum-MAE и snapshot с ограничениями учитывались отдельно; отсутствие
guard-candidate не замещалось красивым средним. Все arms имеют NO_GO_PILOT.

Разница conditioned−plain по locus-bootstrap:
[-0.00036997,+0.00031656]. Она включает0; крошечное улучшение не подтверждает
содержательного эффекта context. Malinois на этой validation остаётся0.38182421.
Новых trained encoder seeds и независимой проверки качества здесь нет.

## Что выяснила дешёвая reference

227-параметровая output-only голова воспроизвела примерно87.65% прежнего
наблюдаемого macroMAE gain. Это существенный аргумент против дальнейшего
усложнения данной donor-prefix ветки ради среднего числа. Нельзя приписывать
весь прежний выигрыш новым последовательностным признакам: значительную часть
можно получить коррекцией исходных трёх прогнозов. Reference стартует сzero
коррекции, в отличие от fittedprefix: это не идентичная initialization ablation.

На одном и том же8192train-probe по стабильномуSHA-порядку:

- Originalbase:MAE0.21091, strong0.30918.
- Fittedprefix:MAE0.20805, strong0.29785.
- Conditioned:MAE0.20739, strong0.29430.

На отложенной validation при этом strong ухудшается0.75302→0.76927. Снижение
training error не переносится. Паттерн согласуется с overfit/распределительным
сдвигом residual correction; он не устанавливает единственную причину и не
доказывает, что любые компактные encoder не способны выиграть.

Решение: **не продолжать подбор голов/гейтов/порогов этой серии**. Текущий research
runtime manifest не изменён; новые NO_GO checkpoints сохраняются как диагностика.
Нужна гипотеза, меняющая информацию/представления и проверяющая обобщение, а не
ещё один способ уменьшить train error на уже виденных основной сетью точках.

## Подготовленная инфраструктура

В ignored `data/processed/reg_prefix_features_v1` сохранено1,589,869,152bytes
float32признаков иbaseline predictions, **без копии измеренных labels**. Cache
привязан к source checkpoint/code/sequence-order/source-cache hashes. Проверены
SHA, coverage, shapes, finite values и полный reloaded end-to-end output. Это
позволяет не повторять backbone forward при будущих обоснованных fixed-feature
диагностиках. Cache не заменяет actual-DNA обучение нового encoder.

Проверены receipts и все nested model/prediction/cache hashes.10целевыхCPUtests
иRuffPASS, включая запрет полного HTTPdownload при игнорировании Range.
Остаток original allocation61057.241112473s; старый shared1200cap не сбрасывался,
этот явно запрошенный continuation имел отдельный shortcap600s. GPU1 не использован.

Основные отчёты:

- `artifacts/reg_construct_context_heads_v1/report.json`
- `artifacts/reg_construct_context_heads_v1/verified_summary.json`
- `artifacts/reg_construct_context_heads_v1/posthoc_diagnostic.json`

## Следующий этап — проверка новых экспериментальных источников

Выполнен selective audit первичного
[Gosai deposit10698014](https://zenodo.org/records/10698014): вместо всего7.94GBZIP
прочитаны30,163bytes (ZIP64оглавление и дваREADME),212members. Отдельно33KBrange
понадобились для заголовка sequence-metadata OL46.attributes. Таблицы измерений
из ZIP не скачаны, новых labels вtraining не добавлено.

README подтверждает несколько важных требований:

- Папка **Training** охватывает raw data первоначальных train/validation/test,
  а не только разрешённый train. Нужен join по утверждённым ID и исходным split.
- OL15 содержит дополнительные oligos, исключённые из опубликованного training
  table. Это лишь кандидаты отдельного expanded-data аудита, не готовыйtrain.
- Для OL15 использовался HepG2_neon; альтернативный HepG2protocol исключён.
  OL41/OL41B имеют cell-specific plasmid preparations, K562 использует mixedpool.
- Авторы отмечают небольшие различия старой обработки и финального ENCODE release;
  нельзя молча менять targets и называть результат точной репродукцией.
- OL46 — отдельная авторская experimental-design validation. Это не наша
  chromosome-validation19/21/X, и её readouts не добавляются в нынешний train.

OL46.attributes имеет ID/вариантные координаты/project/haplotype, но **не содержит
колонку DNAsequence**. Следующий исполняемый порядок: join с соответствующейFASTA
по провереннымID; подтвердить полную длину/репортёр/orientation без усечения;
посчитать exact/RC/near иparent novelty относительно всех известных Gosai inputs;
затем определить отдельный source-aware split/роль новых измерений. Число реально
новых независимых измеренных последовательностей пока неизвестно. Лицензияdeposit
CC-BY-NC-4.0, LOCAL_USE; права на коммерческий/публичный release не расширяются.

Новый range reader отклоняет HTTP200 вместо206, неправильный Content-Range,
изменениеETag и превышение512KBmetadata budget. Архив целиком не скачан, поэтому
егоMD5 не объявляется проверенным; CRC иSHA прочитанных README проверены.

Source-audit artifacts: `artifacts/reg_gosai_archive_inventory_v1/`.
Отдельный publicTableS2web-preview показывал существующие genomic activity rows,
включаяchr7. Они не импортировались/не участвовали вfit или выборе checkpoint;
всеmodel selections завершились до просмотра источника. Это не новая test-оценка
и не повод объявлять известные публичные данные независимым hidden holdout.
