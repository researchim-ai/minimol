# Minimol≤1M: обзор исследований и исполнимый quality план

Дата проверки первоисточников:18ноября2026. Это обновление действующего проекта;
публикации ниже не доказывают superiority нашей ещё не обученной архитектуры.

## Решение

Сохранить supervised short-sequence моделирование как основной путь. Проверить
три ограниченные архитектурные гипотезы и подходящий training recipe. Новые
foundation-модели использовать как научный ориентир/необязательный transfer track,
не делать их зависимостью inference модели≤1000000parameters.

Разрыв на текущем author-validation4096object benchmark:
Minimol1.089M MAE0.426122/Brier0.087534 против Malinois4.107M0.367347/0.076615.
Чтобы сравняться, нужно уменьшить MAE примерно на13.8%. Для2%выигрыша по обоим
показателям ориентиры на ЭТОМ наборе — MAE≤0.3600 и Brier≤0.07508. Это ориентиры,
не гарантии и не абсолютные пороги для другого study. Три seeds и новый независимый
evaluation обязательны для сильного релизного claim.

## Какие результаты литературы действительно применимы

### PARM — Nature,4февраля2026

В работе описан компактный CNN742337parameters и большой promoter-MPRA training
corpus, включая K562/HepG2. Это сильный прецедент малого supervised predictor,
но другая биологическая постановка и объём данных. Promoter-averaged correlations
нельзя сравнивать с нашими per-insert metrics. Проверить дополнительные измерения
и перенос по study; не переносить raw-count/positive-activity Poisson loss прямо
на наши отрицательные/положительные log2FC.
[Статья](https://www.nature.com/articles/s41586-025-10093-z).

Авторский repo имеет custom evaluation license с ограничениями адаптации и
распространения. Реализация/weights не включены в Minimol. Просмотренные скачанные
implementation files удалены; сохранены license/provenance hashes, без запуска.
[Лицензия](https://github.com/vansteensellab/PARM/blob/main/LICENSE).

### DREAM/Prix Fixe — online2024,issue2025

Систематический ablation study показывает значимость trainer и architecture.
CNN и Bi-LSTM сильны на коротких sequences; DREAM-RNN хорошо переносился на human
MPRA. В human MPRA авторы использовали MSE и task-specific adjustments: нельзя
перенести yeast soft-classification objective без проверки. Малый CNN+BiGRU — наша
гипотеза по мотивам результата, не опубликованная1M DREAM реплика.
[Статья](https://pmc.ncbi.nlm.nih.gov/articles/PMC12339383/).

### ConvNova — ICLR2025

Проверяет gated/dilated convolution и dual-branch design на DNA benchmarks.
Приоритетный вывод для нас — протестировать gating и более экономное распределение
ёмкости вместо простого роста width. Заявленные результаты относятся к другим
benchmarks и не подтверждают выигрыш на нашем MPRA.
[Работа](https://arxiv.org/abs/2502.18538).

### AlphaGenome2 — авторский анонс11ноября2026

Самый свежий проверенный здесь результат: condition-specific DNA prediction
с cell state conditioning в разных стадиях сети. Для нас это мотивирует дешёвую
assay-conditioning ablation. Мегабазный genomic context и single-cell supervision
не совпадают с нашим200bp MPRA; напрямую переносить headline gains нельзя.
[Авторы](https://deepmind.google/blog/alphagenome-2-deciphering-how-cells-read-dna-to-better-understand-disease/).

### NTv3 — актуальные авторские docs/работа2026

Объединяет genome pretraining и функциональную supervision в long-context
backbone. Практический вывод — дополнительные функциональные readouts могут быть
важнее самих размеров сети. Не смешивать current release с legacy2025 checkpoints:
авторские docs прямо предупреждают о различиях architecture/API.
[Документация](https://github.com/instadeepai/nucleotide-transformer/blob/main/docs/nucleotide_transformer_v3.md).

### DART-Eval — revision23марта2026; Genome Biology2025

Предупреждают, что преимущества genomic LMs зависят от задачи и режима адаптации;
хорошо настроенные supervised one-hot baselines остаются сильными. Это поддерживает
наш основной supervised маршрут, но не является доказательством превосходства
Minimol над новыми fine-tuned foundation models.
[DART-Eval](https://arxiv.org/abs/2412.05430),
[сравнение representations](https://doi.org/10.1186/s13059-025-03674-8).

### JEPA-DNA2026 и synthetic MPRA supervision,3ноября2026

JEPA-DNA добавляет latent predictive pretraining к generative objectives;
другая свежая работа использует model-generated perturbation labels для Borzoi.
Оба направления интересны как отдельные pretraining/transfer эксперименты,
но не дают прямого подтверждения, что наш1M student обойдёт Malinois. Вторая
работа — preprint, variant-effect task, не наш activity benchmark. KD optional.
[JEPA-DNA](https://arxiv.org/abs/2602.17162),
[MPRA preprint](https://www.biorxiv.org/content/10.64898/2026.11.02.763699v1).

## Что это меняет в нашем проекте

1. Не считать проигрыш нашей адаптации HumanLegNet доказательством плохой
   architecture: joint3output/head, optimizer, batch и schedule отличаются от
   авторских. Зафиксирован только результат нашего bounded adaptation режима.
2. Не обещать большой gain от8bins. Это одна гипотеза о readout; она требует
   контрольного сравнения, а не названия «attention».
3. GroupNorm может менять абсолютную activation information; BatchNorm сохраняет
   другую статистику. Это не установленная причина gap. Проверять normalization
   отдельно и с корректным padding/running statistics.
4. Наш checkpoint selection по Brier и авторские activity objectives различаются.
   Для следующей loss ablation заранее выбрать macroMAE primary с Brier guardrail;
   не менять selection текущих60epoch runs после их начала.
5. Количество epochs не равно одинаковому compute: batch sizes сильно различаются.
   Сравнивать optimizer updates, seen objects, wall/GPU time, convergence curves.

## Ограниченный архитектурный screen

Все финальные candidates≤1000000measured parameters, включая condition/scale
heads. Ни ensemble weights нескольких seeds, ни внешний encoder не скрываются
за названием1M. Каждый candidate получает одинаковые train split и выбранный
training recipe; отличия данных/предобучения выделяются как отдельный track.

A. **AssayPos960954**, реализован. CNN152channels/6blocks,8relative-position bins,
assay-specific pooling,projection96,location/scale heads. RC train augmentation,
canonical inference. Основной следующий candidate, без teacher.

B. **Compact CNN+BiGRU**, запланирован, ещё не реализован/измерен. Мотивные CNN
features→умеренное downsampling→малый bidirectional GRU→assay-specific readout.
Проверить зависимости motifs/spacing без дорогого full Transformer. Downsampling
не должен превращать200bp в один global token. Точный count/profile до train.

C. **Gated CNN**, резерв после A/B. Один контролируемый gating/normalization
вариант с тем же input/readout. Независимая реализация общих convolution ideas;
PARM software не используется. Не объединять gate+BN+новый loss в один непрозрачный
run. Ранее слабая tiny depthwise модель не является проверкой такого варианта.

Завершить текущие canonical/RC60epoch controls. Затем A на оставшемся бюджете.
Если нет существенного выигрыша — B; если есть — сначала3seed confirmation.
Не запускать автоматически десятки configurations и не выдавать single-seed
подбор по inner-dev за независимую проверку.

## Loss/training ablations после архитектурного control

Вариант1: текущий Huber+event Brier. Вариант2: supervised L1+assay-KL с небольшим
hard-event auxiliary term. Helper `masked_l1_assay_kl` реализован и проверен,
но пока НЕ включён в активное обучение. KL только на complete assay rows; L1
на всех observed cells. Это не calibrated categorical interpretation клеток.

Для KL использовать author mean reduction convention, а не незаметно умножать
вес в3раза batchmean. Фиксировать коэффициенты и observed coverage до запусков.
Не копировать Poisson на log2FC и не считать чужие сомнительные optimizer числа
из prose ground truth без проверки кода/learning curves.

LR/schedule: небольшой train-only LR range probe и максимум два заранее заданных
режима warmup/cosine либо OneCycle. Нельзя выбирать удобный batch/epoch по evaluation.
RC augmentation оценить отдельно от shared-weight RC inference. Последнее не
добавляет parameters, но увеличивает вычисления; probability mixture и averaging
location/scale — разные операции, их нельзя молча подменять.

## Данные и последний refit

Текущий source parity подтверждён:668946objects исходного train study,1943790
observed assay cells; training использует534372. Сначала добиться convergence на
этих данных и проверить архитектуры, затем расширять источники.

После выбора architecture/recipe разрешён фиксированный final refit на
train+inner-dev=601961objects с сохранением66985inner-cal. Epoch budget выбрать
до refit. Это на12.65%больше training objects, но прежний inner-dev после этого
нельзя использовать как evaluation. Не утверждать, что прибавка данных гарантирует
закрытие14%quality gap.

Для внешних MPRA: source/task-specific heads или study conditioning, раздельные
scale/normalization, missing-assay masks, chromosome/locus/RC dedup. Клеточная линия
сама по себе не делает episomal/lenti/promoter/enhancer experiments одинаковыми.
Одно совместимое study заранее оставить для независимой проверки. PARM-related
data source/use rights проверять отдельно от software license; data не скачивались
в этом research шаге. Variants/pairs/replicate supervision — отдельный track при
наличии настоящих matched labels, не произвольные мутации с выдуманным ответом.

## Доказательство выигрыша и бюджет

Strong gate:≤1Mparameters,≥2%relative improvement по MAE и Brier против фиксированного
Malinois, paired group CIs с верхней границей delta<0,3consistent seeds, per-assay
MAE guardrail≤3%regression, raw/canonical/shared-RC modes обозначены отдельно.
Для финального claim нужен новый независимый evaluation;19/21/X и7/13 уже открыты.
Если улучшен только один показатель, так и сообщать без общего «обошли».

Текущий R2 allowance12h не сбрасывается:43200s минус2773.1215s ожидания и935.1454s
concurrent profiles, затем все activeGPU0v3 расходы. Следующий A получает только
остаток. B/C/loss/seeds запускать только после profile/admission и учёта этого
остатка; при нехватке сохранить experiment plan/NO_GO, не подменять бюджет.

Строгий A уже заменил ещё не обученный1.057M candidate в очереди:
`artifacts/compact_reg_r2_million_gpu0_v1/status.json`, parent
`artifacts/compact_reg_r2_supervised_gpu0_v3`. Предыдущий follower остановлен
до начала training; frozen history сохранена. Новые pending ветки не запускались.
