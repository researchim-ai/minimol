# RNA author-style benchmark: fresh 40k vs Optimus-style reference

2 декабря 2026. Канонический run: `artifacts/rna_author_benchmark_v1`.
Следующий шаг после [неподтверждённого replicate transfer](RNA_Replicate_Transfer_v3.md).
Две модели реально обучены с нуля на полном новом train и оценены после фиксации
весов. Результат: наша сеть существенно меньше, но по качеству пока уступает reference.

## Что воспроизведено и где границы

По [pinned author notebook](https://github.com/pjsample/human_5utr_modeling/blob/d53df410c7fb3fcd4bc4541bd7e8c6dc52b66fbe/modeling/training_MRL_CNN.ipynb)
проверены rank selection и пример обучения. Протокол source review, права и
отличие независимой реализации от авторской программы:
[review](../LICENSES/Sample2019_Rank_Benchmark_Review.md).
Авторский код прочитан в ignored audit cache, не выполнен/импортирован.
Мы не загружали опубликованные внешние веса.

Данные — pinned GSM3130435 CSV. Берём top **280 000** по `total_reads`,
top **20 000** — test, оставшиеся **260 000** — train. Все top280000 — уникальные
50nt ACGT с finite MRL; строки не выкидывались и labels не обрезались до [0,11].
Всё обучение использует полный train, отдельной validation в этом fixed-budget
пилоте нет. Три фиксированные эпохи, final checkpoint без выбора по test.

Авторский пример читает processed PKL; его exact IDs не опубликованы в проверенном
snapshot. Границы пересекают ties: read count2497 на ranks19986..20008 и267 на
ranks279881..280061 (zero-based). У нас tie-break — исходный CSV row ascending.
Это **author-style rank split**, не сертифицированный exact author test.
Оба сравниваемых run используют строго одинаковые IDs. Нельзя сравнивать эту
MAE напрямую с прежними .386 на другом assay/cohort или выдавать за SOTA.
Архитектура/рецепт уже изучались на общей библиотеке раньше; свежие веса не
делают эту публичную библиотеку никогда ранее не просмотренной external cohort.

В author helper inverse scaler обучается на test labels. В нашей версии scaler
обучается **только по train** и замораживается до inference. Это важно для MAE,
RMSE и coefficient of determination. Pearson correlation squared не меняется
при положительном affine rescaling; находка сама по себе не опровергает
опубликованный correlation-based результат. Мы показываем обе разновидности R²
с отдельными названиями, не смешиваем их.

## Рецепт и участники

Зафиксировано до обучения в `configs/research/rna_author_style_protocol_v1.json`;
SHA кода/протокола в `protocol_lock.json` создан до обоих fit.
Один seed11, batch128, Adam lr.001/betas.9/.999/eps1e-8, MSE по train-standardized
MRL, float32 без TF32, **3 полные эпохи**, никаких teacher/warm-start/HPO.
Для conv/linear обоих участников Xavier uniform/zero bias; одинаковые shuffle
seed, data и update count, но разные архитектуры/FLOPs. Это независимый Torch
эксперимент, не битовая репликация Keras. Три эпохи взяты из runnable training
example; они не устанавливают budget опубликованного main checkpoint.

- `minimol40k`: наша позиционная CNN, **40 065** parameters.
- `optimus_style`: 3×Conv120/k8/same/ReLU, channels-last flatten, Dense40/ReLU,
  dropout.2, linear1, **474 681** parameters. Padding k8 явно asymmetric3/4.
  Это reference архитектуры Optimus, не наша новая архитектура и не оригинальные веса.

Наша сеть меньше в **11,85 раза** (−91,56% parameters).
Оба scientific fit выполнены последовательно на GPU0, allocator cap8%
(~1,92GiB плюс CUDA context), CPU2threads. GPU1 не использовалась.
Update loops: **8,63s / 14,06s**, полные train agent processes **11,78s /16,54s**.
Это измерения на текущем shared host, не гарантия latency или чистый speed benchmark.

## Результат на 20 000 rows

Наша MAE **0,474641**, reference **0,408327**: ошибка нашей модели выше **16,24%**.
RMSE **0,659689 /0,569317**; Spearman **0,918133 /0,943798**.
Pearson r² **0,887399 /0,922106**; coefficient of determination **0,871964 /0,904641**.
Paired MAE delta small−reference **+0,066314**, descriptive bootstrap95
**[+0,061640; +0,071178]**. Заранее заданный критерий улучшения не пройден.
Это один seed, fixed3epochs, просмотренный public author-style benchmark;
нет подтверждения превосходства над оригинальной опубликованной моделью.

Обе модели/карточки доступны отдельно. Default registry v13 сохраняет старые
entry и добавляет `minimol-rna-rep1-rank-40k-v1` и
`reference-optimus-style-rank-475k-v1`. **28 logical entries** включают planned/
reference/history, не означают28своих выпущенных нейросетей.
CLI source catalog v7: прежние38sources, без новой raw data загрузки.

## Инструменты и восстановление

Новый модуль `src/minimol/research_rna_rank.py`:
prepare → train → freeze → evaluate → verify, а также общий model.predict.
Agent runner получил **5 операций**, теперь45. Все остальные backends по умолчанию
CPU; только `rna.rank.train` с явным device=`cuda:0` получает видимость GPU0.
`cuda:1` и передача device другим operations отвергаются. Runner receipt указывает
реальное выбранное устройство. GPU-доступ в ограниченном sandbox может требовать
host execution; логика CPU сохраняется.

После **каждой полной эпохи** атомарно сохраняются веса, Adam state, shuffle
Generator, CPU/CUDA RNG, recipe/data hashes, history. Partial epoch не становится
scorable checkpoint. Resume пишет новый run и требует ту же data/architecture/
device/recipe, сохраняя исходный run. CPU unit test доказал bit-exact equality
1+2 resumed epochs с непрерывными3. Для CUDA сохранение состояний реализовано,
но bit-exact CUDA resume не подтверждён: determinism kernels отдельно не доказан.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.research_rna_rank train \
  artifacts/rna_author_benchmark_v1/prepare_agent_run/data \
  --architecture minimol40k --device cpu --epoch-budget 1 \
  --out artifacts/my_partial

PYTHONPATH=src .venv/bin/python -m minimol.research_rna_rank train \
  artifacts/rna_author_benchmark_v1/prepare_agent_run/data \
  --architecture minimol40k --device cpu \
  --resume artifacts/my_partial/checkpoint.pt --out artifacts/my_resumed
```

Train parser не читает test_inputs/test_labels, даже для выбора checkpoint;
только hashes. Веса обоих полных fit фиксируются до открытия labels оценщиком.
Saved metrics, identities, models и paired bootstrap пересчитаны verify.
Native reload на32rows: обе модели maxdiff0; общий agent model.predict также проверен.
**153tests PASS**, Ruff PASS; один существующий Starlette/httpx warning.
Data/weights/checkpoints/author notebook остаются ignored. LOCAL_USE,
без publication/model release approval. Прежние frozen numerical runtimes не менялись.

## Дальнейшая очередь

1. Выделить development validation **внутри260k train**, до нового обучения.
   На ней сравнить короткий/длинный recipe и фиксированное малое число гипотез
   архитектуры, учитывая read-depth distribution. Текущие20k уже scored:
   не использовать их для выбора гиперпараметров и не называть новую оценку на них
   независимым подтверждением.
2. Для exact author reproduction установить processed PKL/test IDs или воспроизводимый
   historical environment и documented preprocessing, а не угадывать ties.
   Повторение baseline архитектуры с нуля не заменяет проверку опубликованных weights.
3. Для финальной проверки переноса review отдельной designed/human library
   GSM3130443 с annotations и group/overlap audit, freeze моделей до scoring.
   Не подбирать assay calibration на ранее оценённых840 sequences.
4. Продолжить Reg adapter и research sessions. Durable checkpoint backend здесь
   закрывает часть R4, но не означает, что асинхронный универсальный scheduler уже готов.
