# Продолжение обучения — 17 ноября 2026

Актуальное продолжение: [завершённый Decision train, ошибки и следующие gates](Execution_2026_11_17_Next.md).

Обновление Reg: исходный профиль закончил2epochs, но не прошёл admission по
скорости570s>300s. Добавлен новый кэш/array pipeline, активный stage теперь
`reg_array_confirmation_v1`. [Реализация, проверки и бюджет](Reg_Array_Training.md).
Ниже сохранён контекст первого возобновления; старый Reg stage больше не активен.

Это исследовательские запуски, не release candidate. Актуальное состояние брать
из журналов и живых процессов; описанные ниже статусы относятся к моменту запуска.

## Что восстановлено

Исходный `decision_compositions_train_v1` прерван сигналом завершения. В журнале
3585.95s работы, итоговых predictions/quality результатов нет. Его старый observer
остался с PENDING; считать это действующим обучением нельзя. Сохранены checkpoint750
и1000; у checkpoint1000 есть adapter, optimizer, scheduler, RNG и trainer state.
Причину внешнего завершения по этому журналу установить нельзя.

`artifacts/decision_compositions_recovery_v1` продолжает тот же seed11 из
checkpoint1000. Исходные data/code/config hashes проверены, рецепты и gates прежние.
Копии interrupted metadata и checkpoint сохранены в `interrupted_snapshot/`;
старые stage plan/journal не изменены. Оригинальный training directory продолжает
использоваться, чтобы runner проверил исходную подпись и восстановил состояние.
CUDA bit-exact эквивалентность непрерывному train этим не утверждается.

3585.95s conservatively charged до возобновления: остаются около3614s в training
cap2h и7214s в stage cap3h. Job timeout дополнительно удерживает старую попытку.
Новый ledger reservation не выделялся: восстановление расходует прежние3h,
общая консервативная Decision reservation остаётся11.033 из12GPUh.
Idle время остановленной машины не считается временем обучения.

`scripts/resume_decision_training.py` проверяет frozen resume inputs и команду,
отклоняет завершённые runs/исчерпанный budget, передаёт recorded elapsed исходному
runner. После train записывает hashes итоговых weights, run/config/status/summary.
`scripts/report_recovered_composition.py` применяет исходные prospective gates
и дополнительно проверяет receipt metadata и сохранение prior compute charge.

Последующая цепочка автоматическая: development/calibration → temperature →
metrics → diagnostics → robustness по masks7/8 → SDK/API parity. Quiet observer:
`artifacts/decision_compositions_recovery_v1/quality/latest.json`.
PASS_FOR_CONFIRMATION допускает отдельное multi-seed подтверждение; release всегда
NOT_READY. Прерванный старый screen не объявляется научным провалом модели.

## Reg

Host RAM снова доступна: при проверке перед запуском около57GiB, swap свободен.
Старый resource waiter не запускался и deadline истёк; его manifest не продлён.
Выполнен прямой `--resume` исходного `reg_confirmation_v1/execution_plan.json`.
Original failed profile attempt и8h cumulative active-work budget сохранены.

GPU1: профиль positional2epochs, затем admission и только при PASS девять свежих
runs: huber/distribution/positional × seeds11/23/47. Профиль реально прошёл загрузку
534372train/67589development/66985calibration rows; status процесса проверен.
Исходный план останавливается при неудаче профиля; guards не ослаблялись.
Длинный профиль нельзя объявлять прошедшим до admission artifact.

## Проверка живого состояния

Новый `scripts/inspect_training.py` использует только стандартную библиотеку.
Проверяет PID/start token/boot ID coordinator и worker; различает running,
running_unverified и interrupted_or_stale. Старый quality report помечается stale,
если предшествует последней попытке. Не загружает датасеты/torch, не меняет jobs.
Команду выполнять на реальном host: sandbox может показывать другое `/proc`.

```bash
.venv/bin/python scripts/inspect_training.py \
  --stage artifacts/decision_compositions_recovery_v1 \
  --stage artifacts/reg_confirmation_v1 --gpu
```

## Следующие действия по фактическим результатам

1. Сначала дождаться receipts и quality report нового screen; не оценивать sealed
   test и не запускать дубликаты. Старые negative results остаются доступны.
2. При Decision NO_GO изучить ошибки каждого rule mask/case и robustness checks.
   Рост LM/числа epochs без диагностики не является следующим автоматическим шагом.
   Отдельные гипотезы: представление чисел/ограничений, контрфактические train пары,
   специализированный numeric encoder. Новые эксперименты требуют заранее
   зафиксированных данных, baseline сравнения и бюджета, оставшийся screen ограничен.
3. При PASS_FOR_CONFIRMATION зафиксировать сопоставимые дополнительные seeds и
   отдельный confirmation budget в рамках плана. Test остаётся закрыт до выбора
   окончательной конфигурации. Single-seed synthetic pass не доказывает bio качество.
4. Reg: интерпретировать только полный3×3 confirmation с recomputed Brier и paired
   interval-group CI. При провале admission сначала оптимизировать bottleneck,
   перепрофилировать отдельным явно учтённым запуском, затем возвращаться к серии.
5. ADMET/CDS/Rank остаются отдельной линией. Для выпуска нужны реальные task data,
   корректные OOD splits и права использования; успешные synthetic правила их
   не заменяют. Релиз/публикация весов не выполняются этим запуском.

## Проверки

Полный suite:219passed,1slow deselected. Новые проверки покрывают изменённый
checkpoint, исчерпанный budget, command drift, completed replay, отсутствие metadata
receipt, reboot/PID reuse, умерший worker и устаревший quality report.
Ruff для новых scripts/tests и `git diff --check` прошли.
`git ls-files artifacts data/raw data/processed` пуст: эти локальные данные и веса
не отслеживаются git. Новых downloads, commits, push или публикаций не было.
Это не юридическое заключение о правах: LOCAL_USE Reg остаётся, релизная проверка
лицензий/происхождения данных не объявляется завершённой.
