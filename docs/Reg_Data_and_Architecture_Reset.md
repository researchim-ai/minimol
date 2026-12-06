# Новые данные и архитектура: корректировка приоритетов (24Nov2026)

Статус: исследование источников, metadata audit и план. В этом разборе ни новые
обучения, ни массовые загрузки экспериментальных архивов НЕ запускались.
Дистилляция — опция, НЕ единственное решение и не обязательный первый этап.
Лучший checkpoint/testMAE0.3611443531 при1819506params сохранён.

## Где исследование проекта было слишком узким

Последние шаги оптимизировали готовые представления и почти неподвижный encoder.
Было одно короткое late joint обучение с lentiMPRA на готовом ExpandedReg,
но не систематическое functional pretraining на новом большом корпусе с последующим
Gosai fine-tuning. Поэтому NO_GO F1 не означает, что дополнительные данные
бесполезны. Последний activity-gate тоже использовал те же147features;
новой информации в encoder он не добавлял.

Из уже найденных источников реально импортированы Gosai public train,
часть модельных таблиц Agarwal lentiMPRA и Kircher satMut. Sahu/SuRE оставались
roadmap entries, а не выполненными imports. Нельзя выдавать подготовленную
lentiMPRA subset за весь экспериментальный каталог публикации.

## Приоритетные источники с проверенными точками входа

### 1. SuRE / PARM: большой человеческий functional pretraining

[SuRE2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6609452/): K562/HepG2,
геномные фрагменты150–500bp; quantitative reporter counts, отдельные allele effects.
Данные:GSE128325, OSF w5bzq. Число5.9million относится к протестированным SNP,
не числу независимых обучающих DNA. Нужны правильные allelic sequences,
RNA/DNA counts, покрытие и grouping фрагментов/аллелей; hg19 vsGRCh38 учитывать.

[PARM2026](https://doi.org/10.1038/s41586-025-10093-z): promoter-focused data,
GSE301246, variable lengths. Для первоначальных K562/HepG2 моделей описан subset
около10million фрагментов вокруг30607promoters из прежних SuRE измерений;
не считать SuRE и этот subset двумя независимыми корпусами. ВGSE301246 есть
processed normalized fold/test BED и raw counts, другие cell/condition библиотеки.
Объёмы доступных normalized shards порядка80–102MB gzip; собственные fold/test
авторов не заменяют наш held-chromosome purge. Terms конкретных tables ещё
требуют фиксации; article/code license не подставлять вместо data license.

### 2. Sahu2022: экспериментальные random DNA и другая motif grammar

[Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8920891/), GSE180158,
[processed dataset deposit](https://zenodo.org/records/5101420).
Human assays включают HepG2/GP5d/RPE1, random150/170bp и genomic STARR-seq.
Часть model targets — классификация RNA-selected vs input-background, а не
непрерывная Gosai activity. Input-background не означает доказанную неактивность
каждой DNA. Использовать отдельный auxiliary classification head.

Zenodo API audit подтвердил CC-BY-4.0; один смешанный models+data tar.gz,
3485949111bytes, MD5 38c1887f7c4f5137baace397676a0a34. Архив НЕ скачан.
Сначала получить перечень members/README, извлекать нужные processed data,
не исполнять model pickle/code. Модели/optimizer dumps не нужны для импорта.
Именно экспериментальные labels дают новую биологическую информацию;
случайно сгенерированные нами строки без измерений её не дают.

### 3. SHARPR: подходящие клетки и плотные motif perturbations

[Ernst et al.2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5125825/),GSE71279,
[author portal](https://ernstlab.github.io/SHARPR/). K562/HepG2,
145bp reporter constructs tiled across295bp parent regions; ~487k tiles across
15720parents. Не путать4.6million nucleotide inferences с независимыми измеренными
DNA-activity pairs. Использовать measured construct expression; inferred base scores
хранить отдельно. Overlapping tiles одного parent ВСЕГДА группировать.
Terms/actual novelty пока не проверены до training-ready статуса.

### 4. Близкие к нашей цели источники для novelty-first аудита

[Siraj et al., Nature2026](https://doi.org/10.1038/s41586-026-10121-6):
200bp MPRA, есть K562/HepG2/SK-N-SH и другие клетки, variant/satmut библиотеки.
[Deposit15297965](https://zenodo.org/records/15297965) содержит processed MPRA
архив929286104bytes, annotations иsmallmetadata resources. API licenseCC-BY-NC-4.0.
UKBB/GTEx source families могут пересекаться с нашим Gosai; BBJ/другие contexts
и saturation variants требуют sequence-level, parent-level иcoordinate noveltyaudit.
Не обещать220k новых DNA по headline количеству variant loci. Дополнительные клетки
иallelic effects — отдельные outputs, не подмена трёх исходных targets.

[Экспериментальная synthetic CRE library Gosai2024](https://doi.org/10.1038/s41586-024-08070-z):
отдельно протестированы77157natural+synthetic candidates. Проверить measured activity
таблицы и оставшиеся design families; не использовать model prediction columns как
эксперимент. Novelty относительно нашего training table ещё не подсчитана.
Deposit10698014 API licenseCC-BY-NC-4.0; не скачивать весь7.94GBzip/изображения,
если можно взять нужный supplementary processed table. Проверить parent/design
lineages, exact/near-RC overlaps, vector/assay compatibility. Можно выделить часть
как полезный отдельный synthetic-design benchmark вместо потребления всего вtrain.

### 5. Уточнить и расширить уже имеющуюся lentiMPRA

[Agarwal2025](https://doi.org/10.1038/s41586-024-08430-9) включаетlarge/pilot/joint
библиотеки. Сейчас у нас author-model subset365775physical measurements,
310169train,~144827новыхcanonicalDNA относительноGosaitrain. Joint-library/full
processed readouts нужно сопоставить с imported subset; числоновых независимых
элементов пока неизвестно. DOI8219231 licenseCC-BY-4.0 подтверждёнAPI.
Processed quantitative data есть черезENCODE; не брать multi-GB model dumps.

Drosophila DeepSTARR и yeast DREAM могут быть auxiliary исследованиями, но их
вид/TF grammar отличаются: не приоритет над human data с совпадающими клетками.
ATAC/ChIP — полезный supervised prior, но не прямые reporter-activity labels.

## Что фактически проверено в этом разборе

Ignored metadata receipts:`artifacts/reg_source_audit_v2/*_metadata.json`:
5101420(Sahu),8219231(Agarwal),15297965(Siraj),10698014(Gosai).
Сохранены file names/sizes/checksums/license IDs; только metadata, не bulkdata.
Data/code archives и веса из них не исполнялись/не загружались.

Наши raw Gosai train metadata counts до QC:UKBB293743,GTEX363144,CRE12059.
Это НЕ подтверждение novelty нового Siraj и НЕ число retained train627661.
Везде различать source measurements, independent DNA, loci, alleles иfold copies.

Новые datasets не объявлены training-ready: лицензии не для всех подтверждены,
новизна/качество/heldout purge пока не выполнены. CC-BY-NC архивы держать отдельным
research-only потоком; для предполагаемого коммерческого релиза отдельно решить
совместимость условий. Open access статьи не отменяет terms data deposit.

## Как действительно использовать расширение корпуса

1. Schema: sequence,assembly/coordinates,parent/allele/design lineage,study,assay,
   cell,vector/promoter/orientation,measurement_type,target,quality,count/SE,sourcehash.
2. Quantitative activity, binary enrichment, allele effect иinferred scores
   НЕ объединять одной target column/loss. Train-only per-context scales иheads.
3. ПЕРЕД pretraining убрать chr7/13/19/21/X для human genomic источников;
   согласовать assembly, удалить exact/RC иoverlap/parent leakage с held sets.
   De-novo synthetic не имеют обязанных genomic coordinates: проверять происхождение
   иdesignfamily, не объявлять их genomic negatives. Near-duplicate audit отдельно.
4. Сначала frozen corpus+manifest с реальным числом независимых retained examples;
   потом functional pretraining нового encoder иtargetGosai fine-tuning.
   Source-balanced sampling, отдельные heads, измерять negative transfer по клеткам.
5. Контроль — тот же encoder/инициализация иtarget recipe без auxiliary pretraining;
   отдельно отчитывать большее compute/data exposure. Опыт с новыми данными не
   является same-data architecture victory над Malinois.
6. После targettraining снова проверить успешный frozenencoder readout refit.
   Не продолжать только дописывать головы поверх старых fixedfeatures.
7. Все выборы validation-only; новый внешний holdout для сильного релиза;
   known-publictest остаётся ранее изученным, не независимым по новому названию.

## Архитектурные пути, которые всё ещё открыты

A. Multi-depth readout: читать ранние/средние/поздние features, small cell-specific
pooling/смешение. Final576bins probe уже провалился; intermediate signals пока
не проверены. Сначала дешёвый frozen-feature probe, затем при успехе целевая
архитектура. Размер~1.8–2M, не random sweep новыхblocks.

B. Assay-aware adapters: общий detector мотивов + небольшие identity-initialized
FiLM/adapters для assay/vector contexts, отдельные cell outputs. Это способ дать
разным MPRA разделять полезные motifs без требования одинакового readout/шкалы.
Проверять относительно техже данных иencoder с толькоseparateheads; эффект
архитектуры нельзя приписывать просто большему corpus. Сначала оставитьcap2M;
если нужен больший вариант, явно сравнить3–4M с4.107MMalinois, а не обещать1M SOTA.

C. Construct-aware input/позиции/длины: источники содержат145–600bp иразный vector
context. Поддержать полную длину/masks/position ивекторныйcontext, не обрезать
600bp до200 иоставлятьlabel. Заменаone-hot наTransformer сама по себе не рецепт.

Дистилляция отMalinois остаётся третьим, отдельным механизмом переноса знаний,
не необходимым условием A/B ине заменой новых измерений. Начальные архитектурные
гипотезы — обычные инженерные предположения, до опытов преимущество не установлено.

## Порядок работ

Первым — небольшие source/novelty audits: same-assay Siraj/Gosai synthetic,
processed Sahu/SHARPR, SuRE/PARM counts/terms/overlap. Затем выбрать источники
по retained novelty/target compatibility/terms, не по самому большому headline.
Практичный первый новый корпус: имеющаясяlentiMPRA + одинновыйhumanfunctional
источник; остальное подключать по доказанной пользе. Дляtransfer учитьencoder,
а не держать его frozen внадежде чтоlabels сами дадут новыеfeatures.

Изоляция факторов: существующийCNN+Gosai; тотжеCNN+expandedcorpus;
multi-depth/assay-awareCNN+Gosai; лишь затем удачнаяархитектура+expandedcorpus.
Не обязательно запускать4полныхrunсразу: каждый следующий послеdata/profilegates.

Текущий остаток прежней серии2184.8865s, автоматически не увеличен. Достаточно
для отдельных shortprobes/профилей, но НЕ доказано что хватает на functional
pretraining миллионовfragment. Перед такимобучением измеритьthroughput, фиксировать
объём/epochs/compute cap иотдельно учитывать новый бюджет, без сброса старогоledger.
В этомразборе новое обучение не запускалось и часыGPU не выделялись.
