# RNA encoder: проверка фиксированного рецепта на трёх seed

Продолжение [RNA encoder v1](RNA_Sequence_Encoder_v1.md), 2 декабря 2026.
Новая реализация `src/minimol/research_rna_series.py` сохраняет frozen v1 runtime.
Это подтверждение устойчивости полезной собственной модели, а не новый поиск архитектур.

## Воспроизведение

Заранее записанный протокол: `configs/research/rna_encoder_stability_protocol_v1.json`.
В нём SHA исходного отчёта, фиксированные seed 11/29/47, два новых fit,
запрет automatic retry/sweep, test, GPU и публикации. Seed 11 переиспользован;
никакого выбора лучшего seed, ансамбля или замены default-модели.

Для всех запусков: одна и та же directional 50nt RNA, CNN 40 065 параметров,
196 526 train / 24 522 validation, исходный context HEK293/eGFP/unmodified-U/rep2.
Нормализация target только по train; AdamW 0.001/weight decay 0.01,
SmoothL1 beta 1, gradient clip 1, batch 256, CPU 2 threads,
10 полных эпох с лимитом update/validation loop 45 секунд на fit.
Меняются только initialization/dropout/shuffle seed. Чекпоинт выбран по validation MAE,
затем RMSE. Неполная эпоха отбрасывается; неполный бюджет не получает успешный
статус трёхseed confirmation. Лимит fit не включает подготовку и упаковку;
общий agent process имеет отдельный timeout 240 секунд.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.research run \
  configs/research/rna_encoder_stability_v1.json \
  --out artifacts/my_rna_confirmation

PYTHONPATH=src .venv/bin/python -m minimol.research_rna_series verify \
  artifacts/my_rna_confirmation/series
```

Выходной каталог должен быть новым. Runner также предоставляет `rna.series.verify`;
общий `model.predict` принимает исходный CNN v1 и новые seed-v2 модели.
Input требует sequence и явные assay_id/chemistry/cell/cds_context.
Никакого автоматического padding, reverse-complement или преобразования U→T.
Предсказание имеет исходные units ribosomes_per_mRNA и не является измерением.
Native inference новых seed использует локальные веса, normalization и frozen code;
полная source verification дополнительно требует original model/data chain.

## Полученный результат

Канонический run: `artifacts/rna_encoder_stability_v1/train_agent_run/series`.
Два новых fit выполнены последовательно; каждый завершил все 10 эпох.
Seed 11: MAE **0,405164**, RMSE 0,563917, Spearman 0,871156, best epoch 10.
Seed 29: MAE **0,408433**, RMSE 0,564805, Spearman 0,869417, best epoch 10.
Seed 47: MAE **0,417931**, RMSE 0,582632, Spearman 0,867097, best epoch 8.

Средняя MAE **0,410509**, sample std **0,006632**. Все три результата ниже
matched исходного MLP seed11 (0,587792) и Ridge (0,724677).
Среднее CNN ниже фиксированного MLP на **30,16%** и Ridge на **43,35%**.
Это сравнение среднего трёх CNN с фиксированными controls, не новая significance-оценка.
Число параметров неизменно **40 065** — на 46,86% меньше MLP 75 393.

Update/validation loops новых fit заняли **33,93** и **34,03** секунды;
весь train agent process с подготовкой и внутренней проверкой — **75,28** секунды.
Это CPU measurements, не гарантия latency и не сумма всей работы этапа.
Registry v10 сохраняет 25 logical entries и старые default-модели, добавляя hash
новой stability card к CNN. Registry hash check подтверждает целостность evidence;
численную проверку выполняет отдельный verify. Runner теперь имеет 30 typed operations.

Дополнительное сравнение с уже существующей MLP-серией seed 11/29/47:
средняя MAE MLP **0,590941**, CNN **0,410509** — снижение **30,53%**.
Совпадение bundle identity проверено; CNN лучше соответствующего MLP во всех трёх seed.
Полные значения сохранены в `matched_seed_comparison.json` рядом с receipt `status.json`.
Это не сравнение с внешними моделями или новым датасетом.

## Проверки и границы

Unit test доказывает точное воспроизведение original seed11 updates/history/predictions
новым training loop. Проверены typed protocol, защита hash исходной модели,
неизменность исходных весов, одинаковые validation IDs/targets/controls,
train-only normalization, context guard, native reload, агрегаты и tamper rejection.
Старые numerical/SFT/regression modules не редактировались.
Полный focused regression suite: **127 passed**, Ruff PASS. Один существующий
Starlette/httpx deprecation warning. Первый sandbox pytest остановлен после зависания
существующих local HTTP-тестов; весь suite успешно повторён вне sandbox.
Научные fit не повторялись. Полная native verification всех 24 522 validation rows
на каждом seed и source/controls/aggregate checks прошла. Общий agent inference
на 32 rows совпал с saved predictions; max absolute difference 0,0.
Train, verify, model.predict и model.list выполнены через typed runner.

Все три запуска используют одну ранее просматривавшуюся development validation.
Среднее и sample standard deviation описывают initialization variation,
а не доверительный интервал по новым данным. Checkpoint selection использует validation.
Нельзя объявлять независимый test, перенос на новые клетки/химию/репортёры,
превосходство над внешними RNA моделями или готовность публичного релиза.
Нет новых загрузок. Данные/веса остаются в ignored cache с исходными LOCAL_USE условиями.

Следующий содержательный шаг — зафиксированный independent evaluation protocol
с отдельным test, затем расширение источников/контекстов с review прав и split audit.
Продолжать подбор архитектур по этой же validation автоматически не требуется.
Другие независимые очереди платформы: Reg adapter и agent research sessions.
