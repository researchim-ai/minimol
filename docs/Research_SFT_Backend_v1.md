# Общий completion-only SFT backend

2 декабря2026 реализован первый срез R3: локальный LoRA backend для causal LM
на измеренных molecule/RNA chat records. Есть base lock, preflight, обучение,
native reload, generation для базы/адаптера и отдельная strict numeric оценка.
Новый код не зависит от actor/REINFORCE и не меняет исторический Decision trainer.

**Pipeline проверен. Новая полезная биологическая LLM этим этапом не получена.**
Два технических обновления не обеспечили правильный формат ответа. Нет новой
научной победы, independent test или релиза модели.

## Интерфейс

Модуль `minimol.research_sft`:

- `lock-base`: фиксирует локальные safetensors, config/tokenizer, model ID,
  revision и проверенные условия использования;
- `preflight`: проверяет источник train, chat template, токенизацию, длины,
  имена LoRA-модулей и заданный parameter budget;
- `train`: bounded completion-only LoRA с сохранением adapter и receipts;
- `verify`: проверяет hashes и native reload по сохранённому probe;
- `generate`: greedy ответы на публичные validation prompts, отдельно base
  или adapter; gold targets не открываются этим генератором.

В общий agent runner добавлены `llm.preflight`, `llm.train`, `llm.verify`,
`llm.generate`. Всего17операций. Runner по-прежнему CPU-only и скрывает GPU.
Native CLI принимает явно заданный `cuda:0`, но CUDA-путь на этом этапе не
тестировался. Автоматического GPU scheduler, QLoRA, DDP, mixed precision,
gradient checkpointing и resume в новом backend нет. Старые отдельные scripts
могут иметь другие возможности; они не подключаются к этому task contract автоматически.

Подключён и проверен native Qwen2 causal LM. Другие архитектуры требуют
отдельного compatibility smoke; это не обещание поддержки любого HF checkpoint.
Encoder-only, seq2seq и VLM модели не являются целевыми моделями этого v1.

## Данные и loss

SFT читает только train records из R2 export. Перед обучением они повторно
сверяются с исходным **train** Parquet, даже если локальный export manifest
пересчитан после подмены target. Validation/private answers и test Parquet
не парсятся для fit или выбора checkpoint. Общая assembly integrity проверка
может хешировать перечисленные файлы других split без разбора labels.

Используется native `apply_chat_template`. Полный chat должен иметь точный
token prefix, соответствующий system/user + generation prompt. Prefix и padding
имеют labels=-100; loss считается по assistant completion, включая его штатные
template delimiters. Это token NLL, а не MAE/Brier. Silent truncation запрещена:
превышение длины даёт ошибку до обучения. Штатные template tokens сохраняются.

Токенизация/шаблоны сверены с [Transformers chat templates](https://huggingface.co/docs/transformers/chat_templating),
LoRA API — с [PEFT0.18](https://huggingface.co/docs/peft/v0.18.0/package_reference/lora).
Использованные версии записываются в preflight/report; существующее окружение
не обновлялось.

Обучаются только параметры с `lora_` в имени. Optimizer — AdamW, gradient clip1,
seed11, float32, CPU2threads по умолчанию. Budget ограничивает optimizer steps
и время между шагами; текущий microbatch не прерывается по soft timer.
Общий runner дополнительно ограничивает walltime всего дочернего процесса
и его process group. Оценка памяти preflight — лишь размер базовых float32
весов, не peak training memory и не резервирование GPU.

После fit сохраняются adapter, config, preflight, history, train NLL probe,
reload probe и report с hashes. Исходные base weights не копируются и остаются
неизменными. Total parameter count учитывает base плюс adapter, отдельно от
числа обучаемых параметров. Ни NLL, ни exit code не выдаются за bio-качество.

## Проверенный CPU smoke

Использован уже локально кэшированный **Qwen/Qwen2.5-0.5B** с revision
`060db6499f32faf8b98477b0a26969ef7d8b9987`. Веса не скачивались. Apache-2.0
проверена по [model card этой revision](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/README.md).
Это pretrained base, а не Instruct или собственная архитектура Minimol.
Права base не отменяют LOCAL_USE ограничений обучающих данных; публикации нет.

Данные: label-blind ограничение AMES export до32доступных train и8validation.
Config: rank4, q_proj/v_proj, batch1, accumulation1, lr0.0001, max_length512,
max_steps2, soft training timer45сек. Общий process wall budget150сек.

Фактический результат:

- Завершены2optimizer updates; цикл занял **5.151сек** без учёта preflight,
  загрузки весов и последующих verification/generation.
- Base: **494032768** параметров; LoRA: **270336**; всего **494303104**.
- Один train probe: NLL **2.071671 → 1.973687**.
- Native reload: максимальная разница probe logits **0.0**.
- Base weights/config/tokenizer hashes до/после совпали.

**32 — число подготовленных доступных примеров, не фактический train exposure.**
При seed11 два sample draw выбрали index4 дважды. Следовательно, в этом smoke
были2microbatch по одному и тому же примеру. Это зафиксировано отдельно в
`exposure_audit.json`; результат нельзя описывать как научное обучение на32случаях.

Для base и adapter одинаково выполнена greedy generation на всех8pilot
validation prompts с max_new_tokens16. Повторов, JSON-repair или выбора удобного
бюджета по результату не было. **У обоих0/8валидных numeric JSON**.
Strict scorer сохранил `NOT_SCORABLE`, valid coverage0, metrics=null.
Уменьшение train NLL не перенеслось даже в подтверждённую валидность формата.
Полноценное supervised training и научная оценка остаются отдельным будущим
экспериментом с заранее заданным бюджетом, а не автоматическим продолжением smoke.

Это малая уже просмотренная development cohort, не независимый test. Baseline
и adapter сравнивались только как проверка интерфейса; никакой superiority нет.
Данные, adapter и outputs находятся в ignored `artifacts/research_sft_v1/`.

## Команды

Запускать из корня репозитория. Export и base lock должны уже существовать;
входные файлы и data recipes не скачиваются автоматически.

```bash
# Проверка готовности без загрузки полного model в RAM.
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
  HF_HUB_OFFLINE=1 .venv/bin/python -m minimol.research_sft preflight \
  configs/research_sft/qwen05_ames_smoke_v1.json

# Тот же training interface для внешнего исследовательского агента.
PYTHONPATH=src HF_HUB_OFFLINE=1 .venv/bin/python -m minimol.research run \
  configs/research/qwen05_ames_sft_v1.json --out artifacts/NEW_SFT_AGENT_RUN

PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
  HF_HUB_OFFLINE=1 .venv/bin/python -m minimol.research_sft verify \
  artifacts/NEW_SFT_AGENT_RUN/sft_model

PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
  HF_HUB_OFFLINE=1 .venv/bin/python -m minimol.research_sft generate \
  artifacts/NEW_SFT_AGENT_RUN/sft_model --variant adapter --max-rows 8 \
  --max-new-tokens 16 --seconds 45 --out artifacts/NEW_SFT_GENERATION

PYTHONPATH=src .venv/bin/python -m minimol.research_data score \
  artifacts/research_sft_v1/data --predictions artifacts/NEW_SFT_GENERATION/predictions.jsonl \
  --out artifacts/NEW_SFT_SCORE.json
```

`lock-base --help` описывает создание lock для другого локального model directory.
Нужно передать model ID, условия, evidence и дату review. Входные weights должны
быть safetensors; remote code не разрешается. Для generic SFT нужны optional
зависимости Transformers/PEFT/Accelerate, уже имеющиеся в текущем окружении.
Код их не устанавливает автоматически.

Runtime пинит `research_sft.py`, `research_data.py`, `research_specs.py` и
`decision_lora.py`. Перед изменениями этих файлов нужна новая версия runtime,
чтобы не нарушить загрузку уже сохранённых adapters. Сам `research.py` runner
не является frozen numerical dependency.

## Проверки и следующая очередь

**105unit/regression tests прошли**, Ruff прошёл; одно ранее известное
предупреждение Starlette/httpx. На маленьком random-init Qwen2 fixture отдельно
проверены completion/padding masks, exact prefix, отказы при truncation,
projection/parameter budgets, source replay, LoRA update, неизменность base,
native reload, public-only generation, RNA regression preflight и обнаружение изменённых файлов.
Random fixture — технический тест, не биологическая модель.

Следующая продуктовая очередь: расширение **собственных Mol/RNA моделей** на
neural regression/sequence backends, единые inference/model cards и подключение
Reg к общим task contracts. Серии нужны полезные модели для разных задач,
не обязательное абсолютное превосходство по всем метрикам.
Отдельно можно планировать содержательный SFT-пилот с matched data и простым
контролем; текущий двухшаговый smoke не продвигается в registry как готовая модель.
VLM, QLoRA и multi-GPU требуют отдельных adapters и проверок.
